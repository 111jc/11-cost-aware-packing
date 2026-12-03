"""Independent NumPy gradient replay, document-overlap audit, and paired cost reconstruction."""
import csv
import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
from corpus import TABLE, paragraphs, windows
from engine import Adam, BI, D, FI, OI, V, positions

POS=positions().astype(np.float64)
def forward(w, ids, train):
    f=w[FI:OI].reshape(D,D); o=w[OI:BI].reshape(D,V)
    x=w[:FI].reshape(V,D)[ids]+POS[:len(ids)]
    scores=x@x.T/np.sqrt(D)
    scores[np.triu_indices(len(ids),1)]=-np.inf
    att=np.exp(scores-scores.max(axis=1,keepdims=True))
    att/=att.sum(axis=1,keepdims=True)
    ctx=x+att@x
    hidden=np.tanh(ctx@f)
    logit=hidden@o+w[BI:]
    logit-=logit.max(axis=1,keepdims=True)
    prob=np.exp(logit); prob/=prob.sum(axis=1,keepdims=True)
    y=np.arange(len(ids)-1)
    loss=-np.log(prob[y,ids[1:]]).sum()
    if not train: return loss
    prob[-1]=0;prob[y,ids[1:]]-=1
    dh=(prob@o.T)*(1-hidden**2)
    dc=dh@f.T
    da=dc@x.T
    ds=att*(da-(att*da).sum(axis=1,keepdims=True))
    dx=dc+att.T@dc+(ds+ds.T)@x/np.sqrt(D)
    de=np.zeros((V,D))
    np.add.at(de,ids,dx)
    return np.concatenate((de.ravel(),(ctx.T@dh).ravel(),(hidden.T@prob).ravel(),prob.sum(axis=0)))

def mean_ci(values):
    mean=statistics.mean(values)
    assert len(values)==10
    half=2.2621571628540993*statistics.stdev(values)/np.sqrt(len(values))
    return [mean,mean-half,mean+half]

def main():
    cfg=json.loads((ROOT/"config/preregistered.json").read_bytes())
    read=lambda p:json.loads((ROOT/p).read_bytes())
    eval_examples=sum(windows("eval","natural",51733,3),[])
    encoded=[np.array(row[2],dtype=np.intp) for row in eval_examples]
    all_draws=set()
    for seed in cfg["seeds"]:
        for regime in cfg["regimes"]:
            all_draws.update(bytes(x[2]) for row in windows("train",regime,seed,48) for x in row)
    def source_segments(fold):
        return [bytes(TABLE.get(c,0) for c in text) for group in paragraphs(fold).values() for _,_,text in group]
    mains=source_segments("train");pilots=source_segments("dev_train")
    ev=[bytes(x[2]) for x in eval_examples]
    def matches(haystack):
        return [i for i,e in enumerate(ev) if any(e in text for text in haystack)]
    excluded=matches(mains)
    excluded_pilot=matches(pilots)
    keep=[i for i in range(len(ev)) if i not in excluded]
    keep_all=[i for i in keep if i not in excluded_pilot]
    denominator=sum(len(x)-1 for x in ev)
    clean_denom=sum(len(ev[i])-1 for i in keep)
    all_denom=sum(len(ev[i])-1 for i in keep_all)
    overlaps=dict(main_source_full_substrings=excluded,pilot_source_full_substrings=excluded_pilot,
                  exact_sampled=[i for i,e in enumerate(ev) if e in all_draws],contained_sampled=matches(all_draws),
                  eval_unique=len(set(ev)),n_eval=len(ev),train_draws_unique=len(all_draws),
                  clean_n_eval=len(keep),targets=denominator,clean_targets=clean_denom,
                  both_folds_clean_n_eval=len(keep_all),both_folds_clean_targets=all_denom)
    env=read("logs/environment.json");cal=read("logs/calibration.json")
    common=env["startup_s"]+env["warm_s"]
    results=[];start_costs=defaultdict(list);trim_costs=defaultdict(list);both_costs=defaultdict(list)
    for seed in cfg["seeds"]:
        trace=defaultdict(list)
        for line in (ROOT/f"logs/runs/shift-{seed}.jsonl").read_text().splitlines():
            row=json.loads(line)
            if row["ranks"]==1 and row["method"] in ("dual","nemo"):trace[row["method"]].append(row)
        opt=Adam(seed)
        for step,row in enumerate(windows("train","shift",seed,48),1):
            arrays=[np.array(x[2],dtype=np.intp) for x in row]
            w=opt.w.astype(np.float64)
            grad=sum(forward(w,seq,True) for seq in arrays)
            opt.update(grad/sum(len(seq)-1 for seq in arrays))
            if step%4==0:
                w=opt.w.astype(np.float64)
                losses=np.array([forward(w,seq,False) for seq in encoded])
                orig=float(losses.sum()/denominator);clean=float(losses[keep].sum()/clean_denom)
                results.append(dict(seed=seed,step=step,full_nll=orig,filtered_nll=clean,both_filtered_nll=float(losses[keep_all].sum()/all_denom),
                               gpu_dual=trace["dual"][step-1]["val_nll"],gpu_nemo=trace["nemo"][step-1]["val_nll"]))
        block=[v for v in results if v["seed"]==seed]
        hits={}
        for measure,target in [("full_nll",start_costs),("filtered_nll",trim_costs),("both_filtered_nll",both_costs)]:
            hit=next(v["step"] for v in block if v[measure]<=cfg["quality_nll"]);hits[measure]=hit
            for method in trace:
                cutoff=next(v["step"] for v in trace[method] if v.get("val_nll",100)<=cfg["quality_nll"])
                if measure=="full_nll": assert hit==cutoff
                warm=sum(v["step_s"]+v.get("eval_s",0) for v in trace[method][:hit])
                target[method].append((common+warm+(cal["charge_s"] if method=="dual" else 0))/3600)
        for v in block:v.update(original_hit=hits["full_nll"],filtered_hit=hits["filtered_nll"],both_filtered_hit=hits["both_filtered_nll"])
    dst=ROOT/"audit";dst.mkdir(exist_ok=True)
    with (dst/"quality-replay.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
    def change(d):return mean_ci([100*(a/b-1) for a,b in zip(d["dual"],d["nemo"],strict=True)])
    max_diff=max(abs(x["full_nll"]-x[m]) for x in results for m in ("gpu_dual","gpu_nemo"))
    assert max_diff<2e-5
    info=dict(overlaps=overlaps,max_reference_nll_difference=max_diff,
              hits=[[v["seed"],v["original_hit"],v["filtered_hit"],v["both_filtered_hit"]] for v in results if v["step"]==48],
              primary_pct_ci=change(start_costs),filtered_checkpoint_pct_ci=change(trim_costs),
              both_filtered_checkpoint_pct_ci=change(both_costs),
              timing_basis="Frozen 72-example evaluation accounting through each alternative hit. The reduced evaluators have no separate GPU timings.")
    (dst/"leakage-and-cost.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(info))
if __name__=="__main__":main()
