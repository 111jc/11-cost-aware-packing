"""Reduce synchronized raw window measurements to paired, seed-level estimands."""
import csv
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
import numpy as np
from scipy.stats import t as student
from corpus import ROOT, save
from plans import METHODS

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def raw(out):
    for path in sorted((out/"logs/runs").glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)

def interval(x):
    a=np.asarray(x,dtype="d")
    if not len(a): return (None,None,None)
    mean=float(a.mean())
    if len(a)<2: return (mean,None,None)
    half=float(student.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a)))
    return mean,mean-half,mean+half

def write_csv(path, rows):
    if not rows: raise ValueError(f"No rows for {path}")
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def summarize(out):
    cfg=read(ROOT/"config/preregistered.json")
    cal=read(out/"logs/calibration.json"); env=read(out/"logs/environment.json")
    by=defaultdict(list)
    for row in raw(out):
        by[row["regime"],row["ranks"],row["method"],row["seed"]].append(row)
    runs=[]; snapshots=[]
    for (regime,ranks,method,seed),rows in sorted(by.items()):
        rows.sort(key=lambda a:a["step"])
        assert [r["step"] for r in rows]==list(range(1,cfg["max_steps"]+1))
        checkpoints=[r for r in rows if "val_nll" in r]
        hit=next((r["step"] for r in checkpoints if r["val_nll"]<=cfg["quality_nll"]),None)
        prefix=rows[:hit] if hit else rows
        update=sum(r["step_s"] for r in prefix); evaluation=sum(r.get("eval_s",0.) for r in prefix)
        calibration=cal["charge_s"] if method in ("dual","dynapipe","swap") else 0.
        common=env["startup_s"]+env["warm_s"]
        total=common+calibration+update+evaluation
        tokens=sum(r["tokens"] for r in rows); slots=sum(r["slots"] for r in rows)
        targets=sum(r["targets"] for r in rows); times=sum(r["step_s"] for r in rows)
        spans=[max(r["rank_s"]) for r in rows]
        # Critical path replaces the serial sum of rank spans by their maximum;
        # common update and host time is retained. This is a trace projection.
        projected=[r["step_s"]-sum(r["rank_s"])+max(r["rank_s"]) for r in rows]
        runs.append(dict(regime=regime,ranks=ranks,method=method,seed=seed,hit_step=hit,censored=hit is None,
                         calibration_s=calibration,common_s=common,update_to_obs_s=update,eval_to_obs_s=evaluation,
                         warm_to_hit_s=update+evaluation if hit else None,total_to_hit_s=total if hit else None,
                         gpu_h=total/3600 if hit else None,observed_s=total,targets_to_obs=sum(r["targets"] for r in prefix),
                         last_nll=checkpoints[-1]["val_nll"],at_hit_nll=prefix[-1].get("val_nll") if hit else None,
                         valid_tok_s=targets/times,slow_rank_p95_ms=1e3*float(np.quantile(spans,.95)),
                         padding_pct=100*(slots-tokens)/slots,targets_step=targets/len(rows),
                         bags_step=sum(sum(map(len,r["plan"])) for r in rows)/len(rows),
                         planning_ms=1000*sum(r["plan_s"] for r in rows)/len(rows),
                         replay_projection_ms=1e3*float(np.mean(projected)),full_update_s=times,
                         projected_to_obs_s=sum(projected[:len(prefix)]),full_eval_s=sum(r.get("eval_s",0.) for r in rows)))
        for r in checkpoints:
            snapshots.append(dict(regime=regime,ranks=ranks,method=method,seed=seed,step=r["step"],val_nll=r["val_nll"]))
    dest=out/"results"
    write_csv(dest/"runs.csv",runs); write_csv(dest/"learning_curves.csv",snapshots)
    metrics=("gpu_h","total_to_hit_s","warm_to_hit_s","update_to_obs_s","eval_to_obs_s","hit_step","last_nll",
             "valid_tok_s","slow_rank_p95_ms","padding_pct","targets_step","bags_step","planning_ms","replay_projection_ms")
    summary=[]
    for reg,r,m in sorted({(a["regime"],a["ranks"],a["method"]) for a in runs}):
        sample=[a for a in runs if (a["regime"],a["ranks"],a["method"])==(reg,r,m)]
        item=dict(regime=reg,ranks=r,method=m,completed=len(sample),hits=sum(not x["censored"] for x in sample))
        for key in metrics:
            # With any censoring, a complete-group mean time to threshold is unidentified.
            v=[a[key] for a in sample]
            it=interval(v) if None not in v else (None,None,None)
            for suffix,val in zip(("", "_lo", "_hi"),it): item[key+suffix]=val
        summary.append(item)
    write_csv(dest/"methods.csv",summary)
    bykey={(r["regime"],r["ranks"],r["method"],r["seed"]):r for r in runs}
    contrasts=[]
    for reg,r,base in product(cfg["regimes"],cfg["ranks"],[m for m in METHODS if m!="dual"]):
        pairs=[(bykey[reg,r,"dual",s],bykey[reg,r,base,s]) for s in cfg["seeds"]]
        item=dict(regime=reg,ranks=r,baseline=base,paired=len(pairs),paired_hits=sum(a["hit_step"] is not None and b["hit_step"] is not None for a,b in pairs))
        for metric in ("gpu_h","warm_to_hit_s","last_nll","slow_rank_p95_ms","replay_projection_ms"):
            for pct in (False,True):
                key=metric+("_pct" if pct else "_delta")
                vals=[(a[metric]-b[metric])*(100/b[metric] if pct else 1) for a,b in pairs
                      if a[metric] is not None and b[metric] is not None]
                it=interval(vals) if len(vals)==len(pairs) else (None,None,None)
                for suffix,val in zip(("", "_lo", "_hi"),it): item[key+suffix]=val
        contrasts.append(item)
    write_csv(dest/"paired_contrasts.csv",contrasts)
    trajectory=[]
    sv={(r["method"],r["seed"],r["step"]):r["val_nll"] for r in snapshots if r["ranks"]==1 and r["regime"]=="shift"}
    for step in range(cfg["eval_every"],cfg["max_steps"]+1,cfg["eval_every"]):
        ds=[sv["swap",s,step]-sv["dual",s,step] for s in cfg["seeds"]]
        mean,lo,hi=interval(ds)
        trajectory.append(dict(step=step,swap_minus_within_nll=mean,lo=lo,hi=hi,max_abs=max(map(abs,ds))))
    write_csv(dest/"order_ablation.csv",trajectory)
    mechanism=[]
    for reg in cfg["regimes"]:
        for ref in ("linear","nemo"):
            per_seed=[]
            for seed in cfg["seeds"]:
                manifests=read(out/"data/windows"/f"{reg}-{seed}.json")
                changed=0
                delta_proxy=[]
                for a,b,w in zip(by[reg,4,"dual",seed],by[reg,4,ref,seed],manifests,strict=True):
                    ls=[s[2] for s in w["occurrences"]]
                    def groups(row):
                        return [sorted(i for bag in rank for i in bag) for rank in row["plan"]]
                    def bottleneck(gs):
                        x,y,z=cal["coefficients"]
                        return max(sum(x*ls[i]+y*ls[i]**2+z for i in grp) for grp in gs)
                    ga,gb=groups(a),groups(b)
                    changed+=sorted(ga)!=sorted(gb)
                    delta_proxy.append(100*(bottleneck(ga)/bottleneck(gb)-1))
                per_seed.append((100*changed/len(manifests),float(np.mean(delta_proxy))))
            frac,lo,hi=interval([v[0] for v in per_seed])
            pct,pl,ph=interval([v[1] for v in per_seed])
            mechanism.append(dict(regime=reg,baseline=ref,changed_rank_partition_pct=frac,
                changed_lo=lo,changed_hi=hi,fitted_peak_pct_delta=pct,fitted_peak_lo=pl,fitted_peak_hi=ph))
    write_csv(dest/"mechanism.csv",mechanism)
    primary=next(r for r in contrasts if (r["regime"],r["ranks"],r["baseline"])==("shift",1,cfg["strong_baseline"]))
    met=(primary["paired_hits"]==len(cfg["seeds"]) and primary["gpu_h_pct_hi"]<=-cfg["min_saving_pct"]
         and primary["last_nll_delta_hi"]<=cfg["nll_noninferiority"])
    diag=np.array([abs(x["predicted_s"]/x["measured_s"]-1)*100 for x in cal["hold"]])
    physical=lambda rg,m: next(s for s in summary if (s["regime"],s["ranks"],s["method"])==(rg,1,m))
    fastest=min((physical("shift",m) for m in METHODS if m!="dual" and physical("shift",m)["hits"]==len(cfg["seeds"])),
                key=lambda s:s["gpu_h"],default=None)
    max_gap=max(abs(r["val_nll"]-sv["dual",r["seed"],r["step"]]) for r in snapshots
                if r["regime"]=="shift" and r["method"]!="swap")
    brief=dict(total_trajectories=len(runs),total_windows=sum(map(len,by.values())),threshold_hits=sum(not a["censored"] for a in runs),
               physical_gpus=1,primary=primary,primary_saving_rule_passed=bool(met),fastest_observed_baseline=fastest,
               held_shape_median_abs_pct=float(np.median(diag)),held_shape_max_abs_pct=float(max(diag)),
               max_window_preserving_shift_checkpoint_nll_gap=max_gap,order=trajectory,
               actual_update_eval_s=sum(a["full_update_s"]+a["full_eval_s"] for a in runs))
    save(dest/"summary.json",brief)
    print("Reduced",brief["total_trajectories"],"trajectories and",brief["total_windows"],"measured windows")
