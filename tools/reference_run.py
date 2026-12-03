"""Supplementary paired block using unmodified NVIDIA packers and the same training loop."""
import importlib.util
import json
import random
import sys
import time
from pathlib import Path
from unittest.mock import patch
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
if (ROOT/".deps").exists(): sys.path.insert(0,str(ROOT/".deps"))
import experiment as xp
from corpus import CAP,ROOT,identity,windows,digest,save
from engine import GPU,Adam
from report import interval,read,write_csv

SOURCE=ROOT/"data/reference/nemo/algorithms.py"
SOURCE_SHA="91a2eb10cde1a48c1b2b1027b53b478e6c1452633046352717c9936dfaba04df"
assert digest(SOURCE.read_bytes())==SOURCE_SHA
spec=importlib.util.spec_from_file_location("nemo_upstream_algorithms",SOURCE)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
packers={"mffd":module.ModifiedFirstFitDecreasingPacker(CAP),
         "bgk":module.BalancedGreedyKnapsackPacker(CAP)}
local_schedule=xp.schedule

def schedule(method,lengths,cap,ranks,coeff):
    if method=="dual": return local_schedule(method,lengths,cap,ranks,coeff)
    bags=packers[method].pack(lengths)
    groups=[[] for _ in range(ranks)]
    loads=[0]*ranks
    size=lambda bag:sum(lengths[i] for i in bag)
    for bag in sorted(bags,key=size,reverse=True):
        j=min(range(ranks),key=loads.__getitem__)
        groups[j].append(bag); loads[j]+=size(bag)
    assert Counter(i for grp in groups for bag in grp for i in bag)==Counter(range(len(lengths)))
    assert all(size(bag)<=cap for bag in bags)
    return groups

def run(out):
    cfg=read(ROOT/"config/preregistered.json"); cal=read(out/"logs/calibration.json")
    g=GPU(); xp.warm(g)
    held,h=xp.eval_set("eval")
    path=out/"logs/reference_runs.jsonl"
    with path.open("w",encoding="utf-8") as f, patch.object(xp,"schedule",schedule):
        for s in cfg["seeds"]:
            stream=windows("train","shift",s,cfg["max_steps"]); rng=random.Random(s+81913)
            order=[(r,m) for r in cfg["ranks"] for m in ("dual","mffd","bgk")]
            opt={key:Adam(s) for key in order}
            for t,w in enumerate(stream,1):
                rng.shuffle(order)
                for j,(r,m) in enumerate(order):
                    row=xp.step(g,opt[r,m],w,m,r,cal["coefficients"])
                    if t%cfg["eval_every"]==0:
                        tic=time.perf_counter();row["val_nll"]=xp.evaluate(g,opt[r,m].w,held)
                        row["eval_s"]=time.perf_counter()-tic
                    xp.write_line(f,dict(seed=s,step=t,ranks=r,method=m,block_order=j,window_hash=identity(w),**row))
            print("reference",s,flush=True)
    reduce(out)

def reduce(out):
    cfg=read(ROOT/"config/preregistered.json"); cal=read(out/"logs/calibration.json")
    env=read(out/"logs/environment.json"); common=env["startup_s"]+env["warm_s"]
    by={}; plancount=0
    reg="shift"; coeff=cal["coefficients"]
    manifest={s:read(out/"data/windows"/f"{reg}-{s}.json") for s in cfg["seeds"]}
    with (out/"results/reference_certificates.jsonl").open("w",encoding="utf-8") as cert:
        for line in (out/"logs/reference_runs.jsonl").read_text().splitlines():
            row=json.loads(line);s,r,m,t=(row[k] for k in ("seed","ranks","method","step"))
            w=manifest[s][t-1];ls=[x[2] for x in w["occurrences"]]
            assert row["window_hash"]==w["hash"] and row["plan"]==schedule(m,ls,CAP,r,coeff)
            assert row["targets"]==sum(ls)-len(ls) and row["tokens"]==row["slots"]==sum(ls)
            bags=[b for rank in row["plan"] for b in rank]
            cert.write(json.dumps(dict(capacity=CAP,padded=False,lengths=ls,bags=bags),separators=(",",":"))+"\n")
            by.setdefault((s,r,m),[]).append(row);plancount+=1
    singles=[]; lookup={}
    for (s,r,m),rows in by.items():
        assert [z["step"] for z in rows]==list(range(1,cfg["max_steps"]+1))
        hit=next((z["step"] for z in rows if z.get("val_nll",100)<=cfg["quality_nll"]),None)
        warm=sum(z["step_s"]+z.get("eval_s",0) for z in rows[:hit]) if hit else None
        hours=(common+(cal["charge_s"] if m=="dual" else 0)+warm)/3600 if hit else None
        last=rows[-1]["val_nll"]
        lookup[s,r,m]=(hours,warm,hit,last)
        singles.append(dict(seed=s,ranks=r,method=m,hit_step=hit,warm_s=warm,gpu_h=hours,last_nll=last))
    write_csv(out/"results/reference_runs.csv",singles)
    groups=[]
    for r in cfg["ranks"]:
        for m in ("mffd","bgk"):
            pairs=[(lookup[s,r,"dual"],lookup[s,r,m]) for s in cfg["seeds"]]
            allhit=all(a[0] is not None and b[0] is not None for a,b in pairs)
            item=dict(ranks=r,baseline=m,paired_hits=sum(a[0] is not None and b[0] is not None for a,b in pairs))
            for key,vals in [
                ("dual_h",[a[0] for a,b in pairs]),("baseline_h",[b[0] for a,b in pairs]),
                ("delta_h",[a[0]-b[0] for a,b in pairs] if allhit else []),
                ("delta_pct",[100*(a[0]/b[0]-1) for a,b in pairs] if allhit else []),
                ("warm_delta_s",[a[1]-b[1] for a,b in pairs] if allhit else []),
                ("quality_delta",[a[3]-b[3] for a,b in pairs])]:
                mean,lo,hi=interval(vals) if vals and None not in vals else (None,None,None)
                item[key]=mean;item[key+"_lo"]=lo;item[key+"_hi"]=hi
            groups.append(item)
    assert plancount==len(cfg["seeds"])*len(cfg["ranks"])*3*cfg["max_steps"]
    write_csv(out/"results/reference_contrasts.csv",groups)
    save(out/"logs/reference_audit.json",dict(schedules=plancount,source_sha256=SOURCE_SHA,
         certificates_sha256=digest((out/"results/reference_certificates.jsonl").read_bytes()),
         status="Supplementary, post-registration block; dual rerun interleaved with official MFFD and Balanced Greedy Knapsack."))
if __name__=="__main__":
    out=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else ROOT
    (run if (len(sys.argv)<2 or sys.argv[1]=="run") else reduce)(out)
