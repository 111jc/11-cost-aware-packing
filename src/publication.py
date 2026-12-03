"""Generate bilingual numerical exhibits, run Lean, and compile matching IEEE papers."""
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from corpus import ROOT,save
from report import read,interval

def rows(path):
    with path.open(encoding="utf-8",newline="") as f: return list(csv.DictReader(f))

def prove(out):
    base=ROOT/"proof"
    lake=os.environ.get("LAKE") or shutil.which("lake")
    if not lake:
        cached=Path(os.environ.get("LOCALAPPDATA","."))/"codex-math-tools/lean-4.19.0-windows/bin/lake.exe"
        if cached.is_file(): lake=str(cached)
    if not lake: raise RuntimeError("Install Lean v4.19.0 with elan or set LAKE to lake.exe")
    env=os.environ.copy()
    env["PATH"]=str(Path(lake).parent)+os.pathsep+env.get("PATH","")
    log=[]
    def timed(args,expected=True):
        p=subprocess.run([lake,*map(str,args)],cwd=base,env=env,capture_output=True,encoding="utf-8",errors="replace")
        msg=p.stdout+p.stderr
        log.append("$ lake "+" ".join(map(str,args))+"\n"+msg)
        if (p.returncode==0)!=expected: raise RuntimeError(msg)
        return msg
    ver=timed(["env","lean","--version"]); assert "4.19.0" in ver
    timed(["build"])
    ax=timed(["env","lean","Axioms.lean"])
    assert len(re.findall("depends on axioms|does not depend on any axioms",ax))==7
    assert not re.search(r"\b(sorry|admit|axiom)\b", (base/"Packing.lean").read_text(encoding="utf-8"))
    allowed={"propext","Classical.choice","Quot.sound"}
    for group in re.findall(r"\[([^\]]*)\]",ax):
        assert set(group.split(", "))<=allowed
    counts=[]
    def run_certificate(path,expected=True):
        # Lean's Windows executable may decode non-ASCII argv using the system
        # code page. Pass an ASCII relative path, including for external replays.
        with tempfile.TemporaryDirectory(dir=base/".lake") as scratch:
            copied=Path(scratch)/"input.jsonl"
            shutil.copyfile(path,copied)
            return timed(["exe","packingcheck",copied.relative_to(base)],expected)
    for name in ("certificates","reference_certificates"):
        p=out/"results"/(name+".jsonl")
        if not p.exists(): raise FileNotFoundError(p)
        msg=run_certificate(p)
        counts.append(int(re.search(r"Accepted (\d+)",msg)[1]))
    tmp=out/"tmp";tmp.mkdir(exist_ok=True)
    negative=[([1,1],[[0,0]],False,2),([3,2],[[0,1]],False,4),([1,1],[[0,2]],False,2),
              ([3,1],[[0,1]],True,4),([1],[[0],[]],False,2)]
    for lengths,bags,padded,cap in negative:
        p=tmp/"invalid-certificate.jsonl"
        p.write_text(json.dumps(dict(capacity=cap,padded=padded,lengths=lengths,bags=bags))+"\n")
        assert "Rejected schedule" in run_certificate(p,expected=False)
    (out/"logs/lean-build.txt").write_text("\n".join(log),encoding="utf-8")
    (out/"logs/lean-axioms.txt").write_text(ax,encoding="utf-8")
    save(out/"logs/lean-checks.json",dict(main_schedules=counts[0],supplementary_schedules=counts[1],
         rejected_invalid=len(negative),theorems=7,toolchain="leanprover/lean4:v4.19.0"))
    print("Lean verified",counts,"schedules and rejected",len(negative),"invalid certificates")

NAMES={
    "bucket":r"\T{Bucket + pad}{分桶填充}", "ffd":"FFD", "nemo":r"\T{NeMo-style BFD}{NeMo 风格 BFD}",
    "dynapipe":r"\T{DynaPipe-lite}{简化 DynaPipe}", "odc":r"\T{ODC scheduler}{ODC 调度}",
    "linear":r"\T{Token-only}{仅计词元}", "dual":r"\T{Dual cost}{双成本}",
}
ORDER=("bucket","ffd","nemo","dynapipe","odc","linear","dual")
REG={"stationary":r"\T{Stationary}{平稳}","shift":r"\T{Tail shift}{长尾骤增}","natural":r"\T{Natural}{自然长度}"}
def exhibits(out,gen):
    base=out/"results"
    s={(r["regime"],int(r["ranks"]),r["method"]):r for r in rows(base/"methods.csv")}
    c={(r["regime"],int(r["ranks"]),r["baseline"]):r for r in rows(base/"paired_contrasts.csv")}
    p=c["shift",1,"nemo"]; fast=c["shift",1,"linear"]; o=c["shift",1,"odc"]
    b=read(base/"summary.json"); ca=read(out/"logs/calibration.json"); env=read(out/"logs/environment.json")
    mex=next(r for r in rows(base/"mechanism.csv") if r["regime"]=="shift" and r["baseline"]=="linear")
    ck=read(out/"logs/correctness.json"); sup={r["baseline"]:r for r in rows(base/"reference_contrasts.csv") if r["ranks"]=="1"}
    def f(x,n=2): return f"{float(x):.{n}f}"
    def rng(row,key,n=2,mul=1):
        return "["+f(float(row[key+"_lo"])*mul,n)+", "+f(float(row[key+"_hi"])*mul,n)+"]"
    def table(name,lines):
        data="\n".join(" & ".join(ss)+r" \\" for ss in lines)
        (gen/name).write_text("\\newcommand{\\"+Path(name).stem+"rows}{%\n"+data+"\n}\n",encoding="utf-8")
    table("native.tex",[[NAMES[m],f(1e6*float(v["gpu_h"]),1),f(1e3*float(v["warm_to_hit_s"]),1),
                         f(float(v["valid_tok_s"])/1000,1),f(v["padding_pct"],2)]
                        for m in ORDER for v in [s["shift",1,m]]])
    table("regimes.tex",[[REG[reg],f(1e6*float(s[reg,1,"nemo"]["gpu_h"]),1),f(1e6*float(s[reg,1,"dual"]["gpu_h"]),1),
                          "+"+f(c[reg,1,"nemo"]["gpu_h_pct"]),rng(c[reg,1,"nemo"],"gpu_h_pct")]
                         for reg in ("stationary","shift","natural")])
    table("replay.tex",[[NAMES[m],f(v["bags_step"]),f(v["slow_rank_p95_ms"]),f(v["replay_projection_ms"]),
                         f(float(v["valid_tok_s"])/1000,1)] for m in ORDER for v in [s["shift",4,m]]])
    numbers={}
    def put(key,v): numbers[key]=str(v)
    for key,metric,n,mul in (("PrimaryPct","gpu_h_pct",2,1),("PrimaryDelta","gpu_h_delta",2,1e6),
                            ("WarmDelta","warm_to_hit_s_delta",2,1000)):
        put(key,f(float(p[metric])*mul,n));put(key+"CI",rng(p,metric,n,mul))
    for k,row in (("Fast",fast),("Odc",o)):
        put(k+"Pct",f(row["gpu_h_pct"]));put(k+"CI",rng(row,"gpu_h_pct"))
    for k,method in (("Dual","dual"),("Base","nemo"),("Fast","linear")):
        v=s["shift",1,method]
        put(k+"Hours",f(float(v["gpu_h"])*1e6,1))
        put(k+"Warm",f(1000*float(v["warm_to_hit_s"]),1))
    for label,r in (("Mffd",sup["mffd"]),("Bgk",sup["bgk"])):
        put(label+"Pct",f(r["delta_pct"]));put(label+"CI",rng(r,"delta_pct"))
        put(label+"Hours",f(1e6*float(r["baseline_h"]),1))
    put("SuppDualHours",f(1e6*float(sup["mffd"]["dual_h"]),1))
    put("Setup",f(1000*env["startup_s"],1));put("Warmup",f(1000*env["warm_s"],1));put("FitTime",f(1000*ca["charge_s"],1))
    for name,value,n in zip(("AlphaVal","BetaVal","GammaVal"),ca["coefficients"],(3,4,2)):
        put(name,f(1e6*value,n))
    put("FitMedian",f(b["held_shape_median_abs_pct"],1));put("FitWorst",f(b["held_shape_max_abs_pct"],1))
    put("MeanHit",f(s["shift",1,"dual"]["hit_step"],1));put("TargetsShift",f(s["shift",1,"dual"]["targets_step"],1))
    put("ValNll",f(s["shift",1,"dual"]["last_nll"],4))
    put("PartitionDiff",f(mex["changed_rank_partition_pct"],1));put("PredictedChange",f(mex["fitted_peak_pct_delta"],2))
    pr=c["shift",4,"linear"];put("RankDelta",f(pr["slow_rank_p95_ms_delta"],2));put("RankCI",rng(pr,"slow_rank_p95_ms_delta"))
    put("OrderGap",f(b["order"][-1]["swap_minus_within_nll"],4))
    put("OrderCI","["+f(b["order"][-1]["lo"],4)+", "+f(b["order"][-1]["hi"],4)+"]")
    put("OrderMax",f(max(v["max_abs"] for v in b["order"]),4))
    put("TotalWindows",f'{b["total_windows"]:,}');put("Trajectories",b["total_trajectories"])
    put("TrainSec",f(b["actual_update_eval_s"],1))
    put("FinalUpper",f(float(p["last_nll_delta_hi"])*1e9,2))
    put("LogitErr",f(ck["max_reference_logit_error"]*1e8,2));put("GradErr",f(ck["max_packed_sum_gradient_error"]*1e7,2))
    put("NllGap",f(b["max_window_preserving_shift_checkpoint_nll_gap"]*1e8,2))
    put("TinyCases",f'{ck["plan_cases"]:,}')
    rep=read(base/"independent_check.json")
    put("RepPct",f(rep["fresh_primary_pct"]))
    put("RepCI","["+f(rep["fresh_primary_pct_95"][0])+", "+f(rep["fresh_primary_pct_95"][1])+"]")
    audit_primary=read(out/"audit/clean-run/results/summary.json")["primary"]
    put("AuditPct",f(audit_primary["gpu_h_pct"]))
    put("AuditCI",rng(audit_primary,"gpu_h_pct"))
    content="% Generated by src/publication.py from raw-run reductions.\n"
    content+="\n".join(r"\newcommand{\res"+k+"}{"+v+"}" for k,v in numbers.items())+"\n"
    (gen/"numbers.tex").write_text(content,encoding="utf-8")
    return s

def figure(out,gen):
    if (ROOT/".plotdeps").exists(): sys.path.insert(0,str(ROOT/".plotdeps"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    point=defaultdict(dict)
    for row in rows(out/"results/learning_curves.csv"):
        if row["regime"]=="shift" and row["ranks"]=="1":
            point[row["method"],int(row["step"])][int(row["seed"])]=float(row["val_nll"])
    steps=sorted({k[1] for k in point})
    order=rows(out/"results/order_ablation.csv")
    for lang in ("en","zh"):
        zh=lang=="zh"
        if zh:
            available={f.name for f in font_manager.fontManager.ttflist}
            family=next((k for k in ["Microsoft YaHei","Noto Sans CJK SC","SimHei","SimSun"] if k in available),None)
            if not family: raise RuntimeError("Install a Chinese font for the Chinese quality plot.")
        else: family="DejaVu Sans"
        with plt.rc_context({"font.family":family,"font.size":8,"pdf.fonttype":42,"axes.unicode_minus":False}):
            fig,(ax,ax2)=plt.subplots(2,1,figsize=(3.43,2.80),sharex=True,
                                      gridspec_kw={"height_ratios":[1.7,1],"hspace":.16})
            fig.subplots_adjust(left=.18,bottom=.16,right=.98,top=.97)
            y=np.array([interval(list(point["dual",s].values())) for s in steps])
            ax.fill_between(steps,y[:,1],y[:,2],color="#a9c9d6",alpha=.7)
            ax.plot(steps,y[:,0],color="#1d5871",lw=1.65,marker="o",ms=2.6)
            ax.axhline(3.10,color="#9b5726",linestyle="--",lw=.85)
            ax.text(46,3.12,"3.10",ha="right",va="bottom",color="#754219",fontsize=7.4)
            ax.set_ylabel("验证 NLL" if zh else "Validation NLL")
            y2=np.array([[1000*float(z[k]) for k in ("swap_minus_within_nll","lo","hi")] for z in order])
            ax2.fill_between(steps,y2[:,1],y2[:,2],color="#e6c0a6",alpha=.72)
            ax2.plot(steps,y2[:,0],color="#975127",lw=1.2,marker="o",ms=2.1)
            ax2.axhline(0,color="#4e5360",lw=.7,ls=":")
            ax2.set_ylabel("差值 × 1000" if zh else "ΔNLL × 1000")
            ax2.set_xlabel("优化器更新步数" if zh else "Optimizer updates")
            ax2.set_xticks([4,12,20,28,36,44,48])
            for a in (ax,ax2):
                a.set_xlim(3,49)
                a.spines[["top","right"]].set_visible(False)
                a.grid(axis="y",alpha=.17,linewidth=.5)
            fig.savefig(gen/f"quality_{lang}.pdf",metadata={"Creator":"Matplotlib","CreationDate":None})
            plt.close(fig)

def build_papers(out, evidence=None):
    evidence=out if evidence is None else evidence
    dest=out/"paper";dest.mkdir(exist_ok=True)
    if dest!=ROOT/"paper":
        for p in (ROOT/"paper").iterdir():
            if p.suffix in (".tex",".bib"): shutil.copy2(p,dest/p.name)
    gen=dest/"generated";gen.mkdir(exist_ok=True)
    exhibits(evidence,gen);figure(evidence,gen)
    manifest={}
    for lang in ("en","zh"):
        name=f"paper_{lang}"
        p=subprocess.run(["tectonic","--keep-logs","--keep-intermediates",name+".tex"],cwd=dest,capture_output=True,
                         encoding="utf-8",errors="replace")
        log=p.stdout+p.stderr
        (out/"logs"/f"tectonic-{lang}.txt").write_text(log,encoding="utf-8")
        if p.returncode or not (dest/(name+".pdf")).exists(): raise RuntimeError(log)
        aux=(dest/(name+".aux")).read_text(encoding="utf-8")
        obj=dict(labels=dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}",aux)),
                 refs=dict(re.findall(r"\\bibcite\{([^}]+)\}\{([^}]+)\}",aux)),
                 citations=re.findall(r"\\citation\{([^}]+)\}",aux))
        manifest[lang]=obj
        texlog=(dest/(name+".log")).read_text(encoding="utf-8",errors="replace")
        if re.search(r"undefined references|Citation.+undefined|Missing character:|Overfull \\[hv]box",texlog):
            raise RuntimeError("Inspect unresolved references, glyphs or overfull boxes in "+name+".log")
        shutil.copy2(dest/(name+".log"),out/"logs"/(name+".log"))
        for ext in ("aux","bbl","blg","log","out"):
            (dest/f"{name}.{ext}").unlink(missing_ok=True)
    if manifest["en"]!=manifest["zh"]: raise AssertionError("Bilingual labels, citations or numbering differ")
    numeric_macros = [
        sorted(re.findall(r"\\res[A-Za-z]+", (dest/f"paper_{lang}.tex").read_text(encoding="utf-8")))
        for lang in ("en", "zh")
    ]
    if numeric_macros[0] != numeric_macros[1]:
        raise AssertionError("Bilingual statistical values use different macros")
    save(out/"logs/bilingual-numbering.json",manifest)
    print("Compiled both IEEEtran papers with matching numbering and references")
