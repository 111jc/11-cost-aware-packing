"""Replay one trajectory and validate the released final weights with an independent FP64 model."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
if (ROOT/".deps").exists(): sys.path.insert(0,str(ROOT/".deps"))
import numpy as np
from checks import reference
from corpus import digest,windows,save
from engine import Adam,GPU
from experiment import step,evaluate,eval_set
from report import read

def run(out,train=True):
    seed=101; method="dual";regime="shift"
    path=out/"results/checkpoint-shift-101.npy"
    archived=[json.loads(s) for s in (out/"logs/runs/shift-101.jsonl").read_text().splitlines()]
    archived=[r for r in archived if r["method"]==method and r["ranks"]==1 and "val_nll" in r]
    if train:
        cfg=read(ROOT/"config/preregistered.json")
        g=GPU(); opt=Adam(seed); cal=read(out/"logs/calibration.json")["coefficients"]
        held,_=eval_set("eval");trajectory=[]
        for t,w in enumerate(windows("train",regime,seed,cfg["max_steps"]),1):
            step(g,opt,w,method,1,cal)
            if t%cfg["eval_every"]==0: trajectory.append(evaluate(g,opt.w,held))
        errors=[abs(y-r["val_nll"]) for y,r in zip(trajectory,archived,strict=True)]
        assert max(errors)<2e-6
        np.save(path,opt.w,allow_pickle=False)
        save(out/"logs/checkpoint_replay.json",dict(seed=seed,method=method,regime=regime,
             ranks=1,step=cfg["max_steps"],sha256=digest(path.read_bytes()),nlls=trajectory,
             max_abs_vs_archived=max(errors),device=g.device.name))
    meta=read(out/"logs/checkpoint_replay.json")
    assert digest(path.read_bytes())==meta["sha256"]
    w=np.load(path,allow_pickle=False).astype("d")
    examples=sum(windows("eval","natural",51733,3),[])
    n=sum(len(s)-1 for _,_,s in examples)
    score=sum(reference(w,s)[1] for _,_,s in examples)/n
    assert abs(score-archived[-1]["val_nll"])<2e-6
    save(out/"logs/checkpoint_fp64.json",dict(seed=seed,valid_targets=n,nll=score,archived_nll=archived[-1]["val_nll"],
         abs_error=abs(score-archived[-1]["val_nll"]),sha256=meta["sha256"]))
    print("Independent FP64 evaluation:",score,"over",n,"targets")
if __name__=="__main__":
    out=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else ROOT
    run(out,train=len(sys.argv)<2 or sys.argv[1]=="train")
