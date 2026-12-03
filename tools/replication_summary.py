"""Compare the archived experiment with the independent full pipeline invocation."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from corpus import digest,save

def read(p):return json.loads(p.read_bytes())

def compare(base=ROOT,replay=None):
    replay=replay or (base/"replays/independent")
    original=read(base/"results/summary.json")
    rep=read(replay/"results/summary.json")
    condition=rep["primary"]
    assert original["total_windows"]==rep["total_windows"]==20640
    assert original["threshold_hits"]==rep["threshold_hits"]==430
    assert read(base/"config/freeze.json")["config_sha256"]==read(replay/"config/freeze.json")["config_sha256"]
    saved=base/"results/checkpoint-shift-101.npy"
    z=replay/"results/checkpoint-shift-101.npy"
    info=dict(command="python run.py reproduce --out replays/independent", fresh_primary_pct=condition["gpu_h_pct"],
              fresh_primary_pct_95=[condition["gpu_h_pct_lo"],condition["gpu_h_pct_hi"]],
              warm_delta_ms=1000*condition["warm_to_hit_s_delta"],
              warm_delta_ms_95=[1000*condition["warm_to_hit_s_delta_lo"],1000*condition["warm_to_hit_s_delta_hi"]],
              main_trajectories=rep["total_trajectories"],threshold_hits=rep["threshold_hits"],
              checkpoint_sha256=digest(z.read_bytes()),identical_checkpoint_bytes=z.read_bytes()==saved.read_bytes(),
              frozen_design_sha256=read(replay/"config/freeze.json")["config_sha256"],
              independent_raw_sha256={p.name:digest(p.read_bytes()) for p in sorted((replay/"logs/runs").glob("*.jsonl"))},
              independent_reference_raw_sha256=digest((replay/"logs/reference_runs.jsonl").read_bytes()),
              independent_certificates=read(replay/"logs/lean-checks.json"))
    assert info["identical_checkpoint_bytes"]
    save(base/"results/independent_check.json",info)
    print("Independent full-run contrast:",round(info["fresh_primary_pct"],3),"percent")
if __name__=="__main__":compare()
