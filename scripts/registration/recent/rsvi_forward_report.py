"""Evaluate unidirectional covariance on identical starts and the sparse held-out frontier."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc

STRATA=["sequence","stride","preset","mode"]
SCORES=["auc5","auc10","auc20"]


def report(a):
    r=a.root
    out=Path("results")/("rsvi_forward_precision_"+a.split)
    out.mkdir(parents=True,exist_ok=True)
    solve=json.loads((r/"solve-config.json").read_text())
    match=json.loads((r/"match-config.json").read_text())
    configs={"match":match,"solve":solve}
    for k in ("presets","modes","weights","matcher","fitter","derivative"):
        assert match[k]==solve[k]
    seqs=(1,2) if a.split=="dev" else range(6,11)
    use_timing=a.timing and a.split=="holdout"
    if use_timing:configs["timing"]=json.loads((r/"timing-config.json").read_text())
    pairs=[];timings=[]
    ref=pd.read_csv("results/rsvi_covariance_"+("dev" if a.split=="dev" else "confirm")+"/pairs.csv.gz",
                    usecols=["sequence","stride","pair","camera","method","source_ns","target_ns"])
    ref=ref.query("method=='angular_cov' and camera=='cam1'").set_index(["sequence","stride","pair"])
    for seq in seqs:
        for gap in (10,20):
            cell=r/f"seq{seq}/cam1/stride{gap}"
            assert int((cell/"solve.complete").read_text())==200 and int((cell/"match.complete").read_text())==200
            if use_timing:assert int((cell/"timing.complete").read_text())==20
            for i in range(100):
                gt=ref.loc[seq,gap,i]
                for preset in match["presets"]:
                    fn=cell/f"{i:03d}-{preset}.solve.json"
                    v=json.loads(fn.read_text())
                    stamps=[int(t.split("_")[1]) for t in v["ids"]]
                    assert stamps==[gt.source_ns,gt.target_ns]
                    assert len(v["rows"])==len(solve["modes"]) and {b["mode"] for b in v["rows"]}==set(solve["modes"])
                    key=dict(sequence=seq,stride=gap,pair=i,source_ns=stamps[0],target_ns=stamps[1],preset=preset)
                    for b in v["rows"]:
                        pairs.append(dict(key,**dict(b,model=json.dumps(b["model"])),valid=b["model"] is not None,
                                    angle=max(b["rotation"],b["translation_axis"]),replay_max=v["start_replay_max"],
                                    **{k:v[k] for k in ("match_ms","init_ms","decode_ms")}))
                    if use_timing and i%10==0:
                        tt=json.loads((cell/f"{i:03d}-{preset}.timing.json").read_text())
                        assert tt["ids"]==v["ids"]
                        row=tt["row"]
                        assert row["mode"]=="target_cov"
                        old,=[b for b in v["rows"] if b["mode"]=="target_cov"]
                        if old["model"] is not None:
                            np.testing.assert_allclose(row["model"],old["model"],atol=2e-5,rtol=0)
                        else:assert row["model"] is None
                        timings.append(dict(key,**{k:tt[k] for k in ("decode_ms","match_ms","init_ms","wall_ms")},
                                            fit_ms=row["fit_ms"],angle=max(row["rotation"],row["translation_axis"])))
    d=pd.DataFrame(pairs)
    assert d.groupby(["mode","preset"]).size().eq(len(seqs)*200).all() and np.isfinite(d.angle).all()
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    cells=[]
    for key,g in d.groupby(STRATA):
        assert len(g)==100
        cells.append(dict(zip(STRATA,key,strict=True),pairs=len(g),failures=int((~g.valid).sum()),
                     median_rotation=g.rotation.median(),median_axis=g.translation_axis.median(),
                     **{f"auc{k}":auc(g.angle,k) for k in (5,10,20)}))
    s=pd.DataFrame(cells)
    s.to_csv(out/"recording_stride.csv",index=False)
    s["method"]=s.preset+"_"+s["mode"]
    w=s[["sequence","stride","method",*SCORES]].copy()
    lat=[]
    if a.split=="holdout":
        old=pd.read_csv("results/rsvi_student_fivepoint/recording_stride.csv")
        w=pd.concat([w,old[["sequence","stride","method",*SCORES]]],ignore_index=True)
        assert not w.duplicated(["sequence","stride","method"]).any()
        old_time=pd.read_csv("results/rsvi_student_fivepoint/frontier.csv").dropna(subset=["median_ms"])
        assert list(old_time.gpu.unique())==[match["device"]]
        lat.extend(old_time[["method","median_ms","p90_ms"]].to_dict("records"))
    if use_timing:
        t=pd.DataFrame(timings)
        assert len(t)==200
        t.to_csv(out/"timed.csv",index=False)
        for preset,g in t.groupby("preset"):
            lat.append(dict(method=preset+"_target_cov",median_ms=g.wall_ms.median(),p90_ms=g.wall_ms.quantile(.9)))
    wide=w.groupby("method")[SCORES].mean()
    if lat:wide=wide.join(pd.DataFrame(lat).set_index("method"))
    wide.to_csv(out/"frontier.csv")
    comp=[]
    for preset in match["presets"]:
        for k in SCORES:
            by=w.groupby(["sequence","method"])[k].mean().unstack()
            m=preset+"_target_cov"
            for other in by:
                if other==m:continue
                delta=(by[m]-by[other]).to_numpy()
                draws=np.random.default_rng(248).integers(len(delta),size=(5000,len(delta)))
                lo,hi=np.quantile(delta[draws].mean(1),[.025,.975])
                comp.append(dict(metric=k,method=m,baseline=other,delta=delta.mean(),lo=lo,hi=hi,wins=int((delta>0).sum())))
    pd.DataFrame(comp).to_csv(out/"contrasts.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True,layout="constrained")
    for ax,preset in zip(axes,match["presets"],strict=True):
        for mode in ("target_identity","target_cov","constant_source","target_shuffle","central_target_cov"):
            g=s[(s.preset==preset)&(s["mode"]==mode)].groupby("sequence").auc5.mean()
            ax.plot(g.index,100*g,marker="o",label=mode.replace("_"," "))
        ax.set(title="RoMa v2 "+preset,xlabel="TUM recording",xticks=list(seqs))
    axes[0].set_ylabel("Pose AUC@5° (%)")
    axes[-1].legend(fontsize=7)
    fig.savefig(out/"precision.png",dpi=165)
    print(wide.loc[[m for m in wide.index if m.startswith(("fast_","turbo_"))]].round(4))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=("dev","holdout"))
    p.add_argument("--root",type=Path,default=Path("outputs/rsvi-forward-precision"))
    p.add_argument("--timing",action="store_true")
    report(p.parse_args())
