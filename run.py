"""Reproduce in a new output tree; verify or rebuild the archived evidence in place."""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src"))
if (ROOT/".deps").exists():
    sys.path.insert(0,str(ROOT/".deps"))

def main():
    from corpus import digest, fetch, save
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["fetch","develop","freeze","test","summarize","verify","reproduce","paper","proof"])
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    out=(args.out or (ROOT/"replays"/datetime.now().strftime("%Y%m%d-%H%M%S") if args.action=="reproduce" else ROOT)).resolve()
    if args.action=="reproduce" and out.exists() and any(out.iterdir()):
        parser.error("Choose an empty output directory for a fresh reproduction.")
    for sub in ("data","logs","results","config"):
        (out/sub).mkdir(parents=True,exist_ok=True)
    action=args.action
    if action in ("fetch","reproduce"):
        manifest=ROOT/"data/documents.json"
        raw=manifest.read_bytes() if manifest.exists() else None
        available=raw is not None and (ROOT/"data/upstream/LICENSE").is_file()
        if available:
            for source in json.loads(raw):
                target=ROOT/"data/upstream"/source["path"]
                if not target.is_file():
                    available=False
                    break
                if digest(target.read_bytes())!=source["sha256"]:
                    raise ValueError(f"Source hash mismatch: {source['path']}")
        if not available:
            fetch()
            regenerated=manifest.read_bytes()
            if raw is not None and json.loads(raw)==json.loads(regenerated):
                manifest.write_bytes(raw)
            elif (ROOT/"config/freeze.json").exists():
                # Restore the recorded byte representation when recreating a
                # missing manifest on an OS with a different newline convention.
                expected=json.loads((ROOT/"config/freeze.json").read_bytes())["data_sha256"]
                lf=regenerated.replace(b"\r\n",b"\n")
                restored=next((v for v in (lf,lf.replace(b"\n",b"\r\n")) if digest(v)==expected),None)
                if restored is None: raise ValueError("Recreated data manifest differs from the archive")
                manifest.write_bytes(restored)
    if action in ("develop","reproduce"):
        from experiment import GPU, develop
        develop(GPU(),out)
    config=ROOT/"config/preregistered.json"
    def stamp():
        cfg=config.read_bytes()
        lock=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),config_sha256=digest(cfg),
                  pilot_sha256=digest((out/"logs/pilot.jsonl").read_bytes()),
                  data_sha256=digest((ROOT/"data/documents.json").read_bytes()),
                  code={p.name:digest(p.read_bytes()) for p in sorted((ROOT/"src").glob("*")) if p.suffix in (".cl",".py") and p.stem not in ("report","validate","publication")})
        save(out/"config/freeze.json",lock)
    if action in ("freeze","reproduce"): stamp()
    if action in ("test","reproduce"):
        from experiment import GPU, run_main
        lock=json.loads((out/"config/freeze.json").read_text())
        assert digest(config.read_bytes())==lock["config_sha256"]
        for name,h in lock["code"].items():
            assert digest((ROOT/"src"/name).read_bytes())==h
        assert digest((ROOT/"data/documents.json").read_bytes())==lock["data_sha256"]
        assert digest((out/"logs/pilot.jsonl").read_bytes())==lock["pilot_sha256"]
        run_main(GPU(),out,json.loads(config.read_text()),lock["config_sha256"])
    if action=="reproduce":
        subprocess.run([sys.executable,str(ROOT/"tools/reference_run.py"),"run",str(out)],check=True)
        subprocess.run([sys.executable,str(ROOT/"tools/checkpoint.py"),"train",str(out)],check=True)
    if action in ("summarize","verify") and (out/"logs/reference_runs.jsonl").exists():
        subprocess.run([sys.executable,str(ROOT/"tools/reference_run.py"),"reduce",str(out)],check=True)
    if action in ("summarize","verify","reproduce"):
        from report import summarize
        summarize(out)
    if action in ("verify","reproduce"):
        from validate import verify
        verify(out)
        subprocess.run([sys.executable,str(ROOT/"tools/checkpoint.py"),"check",str(out)],check=True)
    if action=="verify" and out==ROOT and (ROOT/"replays/independent/results/summary.json").exists():
        subprocess.run([sys.executable,str(ROOT/"tools/replication_summary.py")],check=True)
    if action in ("proof","verify","reproduce"):
        from publication import prove
        prove(out)
    if action in ("paper","reproduce"):
        from publication import build_papers
        # The submitted manuscripts describe the archived experiment. Fresh timings
        # are reported in the new results directory under their own run identity.
        build_papers(out, evidence=ROOT)
    print(action,"complete:",out)
if __name__=="__main__":
    main()
