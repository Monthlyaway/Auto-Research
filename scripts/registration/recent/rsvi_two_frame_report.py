"""Matched-support scoring of physical-row pose fits against public comparators."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc

IDS = ["sequence","camera","stride","pair","source_ns","target_ns"]


def collect(a):
    rows, configs = [], {}
    for seq in a.sequences:
        for cam in ("cam1","cam0"):
            for gap in (10,20):
                tag=f"seq{seq}/{cam}/stride{gap}"
                folder=a.fit/tag
                cfg=json.loads((folder/"config.json").read_text())
                configs[tag]=cfg
                expected=cfg["extractor"]["pairs"]
                assert len(expected)==100
                if a.additional:
                    supplement=json.loads((a.additional/tag/"config.json").read_text())
                    assert supplement["extractor"]==cfg["extractor"]
                    configs[tag+"/additional"]=supplement
                modes=[
                    ("7ac_example",a.solvers,"MSAC","ac_rs_7direct"),
                    ("gs_example",a.solvers,"MSAC","gs_5pt"),
                    ("7ac_affine_lm",a.lm,"MAGSAC","ac_rs_7direct")]
                if cam=="cam1":
                    if a.physical_lm:
                        modes.append(("7ac_physical_times",a.physical_lm,"MAGSAC","ac_rs_7direct"))
                    if a.dfrsc:
                        modes.extend([(f"dfrsc_{m}",a.dfrsc,"MSAC",m) for m in ("gs_5pt","ac_rs_7direct")])
                for name,src,score,_ in modes:
                    conf=json.loads((src/tag/score/"config.json").read_text())
                    assert conf["extractor"]["pairs"]==expected
                    configs[tag+"/"+name]=conf
                for i,(s,t) in enumerate(expected):
                    ids=(seq,cam,gap,i,int(s.split("_")[1]),int(t.split("_")[1]))
                    current=json.loads((folder/f"{i:03d}.json").read_text())
                    if a.depth:
                        current+=json.loads((a.depth/tag/f"{i:03d}.json").read_text())
                    if a.additional:
                        extra=json.loads((a.additional/tag/f"{i:03d}.json").read_text())
                        current.extend({**v,**extra["diagnostic"]} for v in extra["fits"])
                    for v in current:
                        assert tuple(v[key] for key in IDS)==ids
                        v["pipeline_ms"]=v["match_ms"]+v["ms"]+v["initial_solver_ms"]+(v.get("depth_ms") or 0.)+v.get("prepare_ms",0.)
                    for name,src,score,method in modes:
                        v=json.loads((src/tag/score/f"{i:03d}-{method}.json").read_text())
                        assert tuple(v[key] for key in IDS)==ids
                        tr=v["physical_time"]
                        current.append(dict(**dict(zip(IDS,ids)),method=name,valid=v["valid"],
                            truth_available=tr is not None,rotation=tr["rotation"] if tr else np.nan,
                            translation_axis=tr["translation_axis"] if tr else np.nan,baseline_m=tr["baseline_m"] if tr else np.nan,
                            ms=v["solver_ms"],match_gpu=v["gpu"],match_ms=v["match_ms"],n_acs=v["n_acs"],
                            initial_solver_ms=0.,pipeline_ms=v["match_ms"]+v["solver_ms"],model=v["model"]))
                    assert len({v["truth_available"] for v in current})==1
                    assert len({v["method"] for v in current})==len(current)
                    for v in current:
                        v["model"]=json.dumps(v["model"])
                        v["omega"]=json.dumps(v["omega"]) if "omega" in v else ""
                        if v["truth_available"]:
                            assert np.isfinite([v["rotation"],v["translation_axis"]]).all()
                    rows.extend(current)
    d=pd.DataFrame(rows)
    d["angle"]=d[["rotation","translation_axis"]].max(axis=1)
    return d,configs


def report(a):
    d,cfg=collect(a)
    out=a.output
    out.mkdir(exist_ok=True,parents=True)
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"configs.json").write_text(json.dumps(cfg,indent=2)+"\n")
    scores,contrasts,aggregated=[],[],[]
    for (seq,cam,gap),frame in d.groupby(["sequence","camera","stride"]):
        assert frame.groupby("method").size().eq(100).all()
        valid=frame.query("truth_available")
        wide=valid.pivot(index="pair",columns="method",values="angle")
        assert not wide.isna().any().any()
        for name in wide:
            rr=frame.query("method==@name")
            scores.append(dict(sequence=seq,camera=cam,stride=gap,method=name,pairs=len(wide),failures=(~rr.valid).sum(),
                       **{f"auc{k}":auc(wide[name],k) for k in [5,10,20]},
                       median_rot=rr.query("truth_available").rotation.median(),
                       median_t=rr.query("truth_available").translation_axis.median()))
    s=pd.DataFrame(scores)
    s.to_csv(out/"scores.csv",index=False)
    for (cam,method),g in s.groupby(["camera","method"]):
        for k in [5,10,20]:
            name=f"auc{k}"
            seq=g.groupby("sequence")[name].mean()
            pairs=d.query("truth_available and camera==@cam and method==@method")
            aggregated.append(dict(camera=cam,method=method,threshold=k,recordings=len(seq),pairs=len(pairs),
                                   macro=seq.mean(),pooled=auc(pairs.angle,k)))
            if method not in ("physical","false_rolling","depth_physical","depth_false_rolling",
                              "polished_physical","polished_pose","gs_physical","gs_pose"):
                continue
            for baseline in ("7ac_example","7ac_affine_lm","7ac_physical_times","pose_only","permuted","rectified",
                             "dfrsc_gs_5pt","dfrsc_ac_rs_7direct","depth_pnp","depth_pose_only",
                             "physical","reversed_physical","reversed_pose","gs_example"):
                if baseline==method:continue
                reference=s.query("camera==@cam and method==@baseline").groupby("sequence")[name].mean()
                if reference.empty: continue
                assert reference.index.equals(seq.index)
                dif=seq-reference
                ci=[np.nan,np.nan]
                if len(dif)>1:
                    ix=np.random.default_rng(248).integers(len(dif),size=(5000,len(dif)))
                    ci=np.quantile(dif.to_numpy()[ix].mean(1),[.025,.975])
                contrasts.append(dict(camera=cam,method=method,baseline=baseline,threshold=k,sequences=len(seq),
                                      change=dif.mean(),wins=(dif>0).sum(),lo=ci[0],hi=ci[1]))
    summary=pd.DataFrame(aggregated)
    summary.to_csv(out/"aggregate.csv",index=False)
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    d.groupby(["camera","method","match_gpu"]).agg(pairs=("pair","size"),initial_ms=("initial_solver_ms","median"),
                 fit_ms=("ms","median"),match_ms=("match_ms","median"),depth_ms=("depth_ms","median"),
                 pipeline_ms=("pipeline_ms","median"),min_n_acs=("n_acs","min")).to_csv(out/"timing.csv")
    if "accepted" in d:
        g=d.loc[d.method=="polished_pose"].copy()
        g["accept_fraction"]=g.accepted/g.n_acs.clip(lower=1)
        g.groupby(["sequence","camera","stride"])[["accept_fraction","mean_shift","original_gt_sampson_px",
            "polished_gt_sampson_px","reversed_gt_sampson_px","prepare_ms"]].median().to_csv(out/"patch_diagnostics.csv")
    wide=s.query("camera=='cam1'").pivot(index=["sequence","stride"],columns="method",values="auc5")
    plot=[m for m in ("7ac_affine_lm","7ac_physical_times","pose_only","rectified","physical","polished_pose",
                       "polished_physical","gs_physical","depth_physical","dfrsc_ac_rs_7direct") if m in wide]
    fig,ax=plt.subplots(figsize=(max(6.4,.65*len(wide)),3.6),layout="constrained")
    wide[plot].plot.bar(ax=ax,rot=0)
    ax.set(ylabel="Pose AUC@5°",xlabel="Recording / stride",ylim=(0,1))
    ax.legend(fontsize=7,ncol=3)
    fig.savefig(out/"pose.png",dpi=160)
    print(wide.round(3).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequences",type=int,nargs="+",required=True)
    p.add_argument("--fit",type=Path,default=Path("outputs/rsvi-fit-bearings"))
    p.add_argument("--solvers",type=Path,default=Path("outputs/rsvi-solver"))
    p.add_argument("--lm",type=Path,default=Path("outputs/rsvi-roma-affine-lm"))
    p.add_argument("--physical-lm",type=Path)
    p.add_argument("--depth",type=Path)
    p.add_argument("--additional",type=Path)
    p.add_argument("--dfrsc",type=Path)
    p.add_argument("--output",type=Path,required=True)
    report(p.parse_args())
