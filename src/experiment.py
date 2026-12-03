"""Run the development calibration, pilot or frozen held-out workloads."""
import csv
import hashlib
import json
import math
import platform
import random
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
from corpus import ROOT, CAP, SHIFT_AT, WINDOW, V, digest, save, identity, windows
from engine import GPU, D, P, Adam, initial, layout
from plans import METHODS, first_fit, schedule
from checks import check

now = time.perf_counter

def write_line(f, x):
    f.write(json.dumps(x,separators=(",",":"))+"\n")

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def eval_set(fold):
    # Identical evaluation examples and ordering for every method, seed and workload.
    examples = sum(windows(fold,"natural",51733,3),[])
    order = list(range(len(examples)))
    lengths=[len(e[2]) for e in examples]
    bags=first_fit(order,lengths,CAP)
    return [layout([examples[i][2] for i in bag]) for bag in bags], identity(examples)

def evaluate(g, w, held):
    g.upload(w)
    nll = sum(g.run(m,train=False)[0].sum(dtype="d") for m in held)
    return float(nll/sum(np.count_nonzero(m[:,1]>=0) for m in held))

def step(g, opt, window, method, ranks, coeff):
    tic = now()
    lengths = [len(e[2]) for e in window]
    pl = schedule(method,lengths,CAP,ranks,coeff)
    planning = now()-tic
    g.upload(opt.w)
    grad=np.zeros(P)
    nll=0.; slots=0; spans=[]
    for rank in pl:
        t = now()
        for bag in rank:
            m=layout([window[i][2] for i in bag],method=="bucket")
            loss,grad_sum,_=g.run(m)
            grad+=grad_sum
            nll+=float(loss.sum(dtype="d"))
            slots+=len(m)
        spans.append(now()-t)
    tok=sum(lengths)
    targets=tok-len(lengths)
    opt.update(grad/targets)
    return dict(step_s=now()-tic,plan_s=planning,rank_s=spans,targets=targets,tokens=tok,slots=slots,
                nll=nll/targets,plan=pl)

def warm(g):
    g.upload(initial(44))
    for _ in range(3):
        g.run(layout([tuple(range(16))]*4))

def develop(g, out):
    start=now()
    warm(g)
    warm_s=now()-start
    save(out/"logs/environment.json",dict(time_utc=datetime.now(timezone.utc).isoformat(),os=platform.platform(),
         python=sys.version,versions={k:version(k) for k in ("numpy","scipy","pyopencl","pytools","platformdirs","typing_extensions")},
         platform=g.device.platform.name,chip=g.device.name,driver=g.device.driver_version,opencl=g.device.version,
         opencl_c=g.device.opencl_c_version,device_memory=int(g.device.global_mem_size),buffer_bytes=g.buffer_bytes,
         gpu_count_used=1,startup_s=g.startup_s,warm_s=warm_s,D=D,V=V,params=P))
    correct=check(g); save(out/"logs/correctness.json",correct)
    rng=random.Random(92)
    fit_shapes=[[n]*m for n in (16,32,48,72,112) for m in (1,2,4) if m*n<=CAP]
    hold_shapes=[[13,41,97],[29,61],[23,43,64,115],[126],[36,73,101]]
    rows=[]
    def measure(shapes,split):
        order=[s for s in shapes for _ in range(9)]
        rng.shuffle(order)
        for lengths in order:
            m=layout([tuple((j*3)%V for j in range(n)) for n in lengths])
            start=now()
            g.run(m)
            rows.append(dict(split=split,lengths=lengths,s=now()-start))
    tic=now()
    measure(fit_shapes,"fit")
    x=np.array([[sum(s),sum(n*n for n in s),len(s)] for s in fit_shapes])
    y=np.array([np.median([v["s"] for v in rows if v["lengths"]==s]) for s in fit_shapes])
    norms=np.linalg.norm(x,axis=0)
    coeff=nnls(x/norms,y)[0]/norms
    charge=now()-tic
    measure(hold_shapes,"held_shape")
    pred=lambda s:float(np.dot(coeff,[sum(s),sum(n*n for n in s),len(s)]))
    hold=[dict(lengths=s,measured_s=float(np.median([z["s"] for z in rows if z["lengths"]==s])),
               predicted_s=pred(s)) for s in hold_shapes]
    save(out/"logs/calibration.json",dict(coefficients=coeff.tolist(),charge_s=charge,observations=rows,hold=hold))
    train=windows("dev_train","stationary",357,36)
    held,held_hash=eval_set("dev_eval")
    opts={m:Adam(357) for m in METHODS}
    with (out/"logs/pilot.jsonl").open("w",encoding="utf-8") as f:
        for i,window in enumerate(train,1):
            order=list(METHODS); rng.shuffle(order)
            for m in order:
                row=step(g,opts[m],window,m,1,coeff)
                if i%4==0: row["val_nll"]=evaluate(g,opts[m].w,held)
                write_line(f,dict(step=i,method=m,window_hash=identity(window),eval_hash=held_hash,**row))
    print("pilot",[(r["step"],r["val_nll"]) for r in map(json.loads,(out/"logs/pilot.jsonl").read_text().splitlines())
                   if r["method"]=="dual" and "val_nll" in r],flush=True)

def run_main(g, out, cfg, frozen_hash):
    env=read(out/"logs/environment.json")
    cal=read(out/"logs/calibration.json")
    coeff=cal["coefficients"]
    held,held_hash=eval_set("eval")
    warm(g)
    seeds=cfg["seeds"]; regimes=cfg["regimes"]
    save(out/"logs/test_environment.json",dict(time_utc=datetime.now(timezone.utc).isoformat(),
         config_sha256=frozen_hash,device=g.device.name,driver=g.device.driver_version,startup_s=g.startup_s,
         eval_hash=held_hash,eval_targets=sum(int((m[:,1]>=0).sum()) for m in held)))
    directory=out/"logs/runs"; directory.mkdir(parents=True,exist_ok=True)
    jobs=[(s,r) for s in seeds for r in regimes]; random.Random(8907).shuffle(jobs)
    for seed,regime in jobs:
        name=f"{regime}-{seed}"
        stream=windows("train",regime,seed,cfg["max_steps"])
        path=directory/(name+".jsonl")
        manifests=[dict(step=t,hash=identity(w),occurrences=[(d,key,len(ids)) for d,key,ids in w])
                   for t,w in enumerate(stream,1)]
        save(out/"data/windows"/(name+".json"),manifests)
        # Block pairing: each update executes every live method on the same window
        # with independent weights, before any method advances to the next update.
        jobs2=[(r,m) for r in cfg["ranks"] for m in METHODS]
        opts={j:Adam(seed) for j in jobs2}
        if regime=="shift":
            jobs2.append((1,"swap")); opts[(1,"swap")]=Adam(seed)
        rng=random.Random(8251+seed)
        with path.open("w",encoding="utf-8") as f:
            for t,w in enumerate(stream,1):
                order=list(jobs2);rng.shuffle(order)
                for k,(r,m) in enumerate(order):
                    chosen=stream[(t-1)^1] if m=="swap" else w
                    row=step(g,opts[(r,m)],chosen,"dual" if m=="swap" else m,r,coeff)
                    if t%cfg["eval_every"]==0:
                        tic=now()
                        row["val_nll"]=evaluate(g,opts[(r,m)].w,held)
                        row["eval_s"]=now()-tic
                    write_line(f,dict(seed=seed,regime=regime,ranks=r,method=m,step=t,block_order=k,
                                      window_hash=identity(chosen),**row))
                f.flush()
        print("completed",name,flush=True)
