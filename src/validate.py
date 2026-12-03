"""Reconstruct every workload, audit packing equivalence, and emit the Lean input."""
import json
from collections import Counter
from pathlib import Path
from corpus import ROOT,CAP,DOMAINS,WINDOW,identity,windows,digest,save
from plans import METHODS,schedule
from report import raw,read
from experiment import eval_set

def verify(out):
    cfg=read(ROOT/"config/preregistered.json")
    lock=read(out/"config/freeze.json"); env=read(out/"logs/test_environment.json")
    assert lock["config_sha256"]==digest((ROOT/"config/preregistered.json").read_bytes())==env["config_sha256"]
    assert lock["frozen_utc"] < env["time_utc"]
    for n,h in lock["code"].items(): assert digest((ROOT/"src"/n).read_bytes())==h
    assert lock["pilot_sha256"]==digest((out/"logs/pilot.jsonl").read_bytes())
    assert lock["data_sha256"]==digest((ROOT/"data/documents.json").read_bytes())
    manifests=read(ROOT/"data/documents.json")
    assert len(set(e["path"] for e in manifests))==len(manifests)
    for e in manifests: assert digest((ROOT/"data/upstream"/e["path"]).read_bytes())==e["sha256"]
    val,val_hash=eval_set("eval")
    assert val_hash==env["eval_hash"]
    lookup={}; sample_paths=set(); fold_docs={f:{e["path"] for e in manifests if e["fold"]==f}
                                             for f in ("train","eval","dev_train","dev_eval")}
    for seed in cfg["seeds"]:
        for reg in cfg["regimes"]:
            gu=windows("train",reg,seed,cfg["max_steps"])
            saved=read(out/"data/windows"/f"{reg}-{seed}.json")
            for step,(w,ref) in enumerate(zip(gu,saved,strict=True),1):
                hashes=identity(w)
                occurrences=[[d,k,len(ids)] for d,k,ids in w]
                assert ref==dict(step=step,hash=hashes,occurrences=occurrences)
                assert Counter(d for d,k,ids in w)==Counter({d:WINDOW//2 for d in DOMAINS})
                sample_paths.update(k.split("#")[0] for _,k,ids in w)
                lookup[seed,reg,step]=(hashes,[len(e[2]) for e in w])
    assert sample_paths<=fold_docs["train"] and not sample_paths&fold_docs["eval"]
    coeff=read(out/"logs/calibration.json")["coefficients"]
    keys=set(); orders=Counter()
    cert=out/"results/certificates.jsonl"
    with cert.open("w",encoding="utf-8") as f:
        for row in raw(out):
            s,reg,r,m,t=(row[k] for k in ("seed","regime","ranks","method","step"))
            key=(s,reg,r,m,t)
            assert key not in keys
            keys.add(key)
            orders[s,reg,t,row["block_order"]]+=1
            h,ls=lookup[s,reg,((t-1)^1)+1 if m=="swap" else t]
            assert row["window_hash"]==h
            p=schedule("dual" if m=="swap" else m,ls,CAP,r,coeff)
            assert row["plan"]==p and len(row["rank_s"])==r
            bags=[bag for rank in p for bag in rank]
            slots=sum(len(bag)*max(ls[i] for i in bag) if m=="bucket" else sum(ls[i] for i in bag) for bag in bags)
            assert (slots,sum(ls),sum(ls)-len(ls))==(row["slots"],row["tokens"],row["targets"])
            assert 0<=sum(row["rank_s"])<=row["step_s"] and row["nll"]>0
            assert ("val_nll" in row)==(t%cfg["eval_every"]==0)
            f.write(json.dumps(dict(capacity=CAP,padded=m=="bucket",lengths=ls,bags=bags),separators=(",",":"))+"\n")
    expected={(s,reg,r,m,t) for s in cfg["seeds"] for reg in cfg["regimes"] for r in cfg["ranks"]
              for m in list(METHODS)+(["swap"] if reg=="shift" and r==1 else [])
              for t in range(1,cfg["max_steps"]+1)}
    assert keys==expected and set(orders.values())=={1}
    save(out/"logs/audit.json",dict(schedules=len(keys),source_files=len(manifests),training_files=len(sample_paths),
         independent_eval_files=len(fold_docs["eval"]),verified_eval_targets=env["eval_targets"],freeze_precedes_test=True,
         valid_plans_per_seed_regime=True,certificates_sha256=digest(cert.read_bytes())))
    print("Audited all",len(keys),"plans and source/target identities")
