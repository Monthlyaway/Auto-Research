"""Compare both release derivatives at identical points and native solver settings."""
import argparse
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc
from rsvi_two_frame_report import IDS


def collect(a):
    rows, configs = [], {}
    for seq in a.sequences:
        for cam in ("cam0","cam1"):
            for gap in (10,20):
                tag=f"seq{seq}/{cam}/stride{gap}"
                cache=a.root/"rsvi-branch"/tag/"acs.h5"
                with h5py.File(cache) as h:
                    branch=json.loads(h.attrs["config"])
                    assert h.attrs["complete"] and len(h["acs"])==100
                    attrs=[dict(h["acs"][str(i)].attrs) for i in range(100)]
                for score, suffix, method in (("MSAC","solver","gs_5pt"),("MSAC","solver","ac_rs_7direct"),
                                              ("MAGSAC","affine-lm","ac_rs_7direct")):
                    name={"gs_5pt":"gs"}[method] if method=="gs_5pt" else "affine_lm" if score=="MAGSAC" else "example"
                    for mode in ("original","corrected"):
                        if mode=="original":
                            prefix="rsvi" if suffix=="solver" else "rsvi-roma"
                        else: prefix="rsvi-branch"
                        base=a.root/(prefix+"-"+suffix)/tag/score
                        cfg=json.loads((base/"config.json").read_text())
                        assert cfg["extractor"]["pairs"]==branch["pairs"]
                        if mode=="corrected": assert cfg["extractor"]==branch
                        configs["/".join((tag,mode,name))]=cfg
                        for i, ids in enumerate(branch["pairs"]):
                            v=json.loads((base/f"{i:03d}-{method}.json").read_text())
                            actual=(seq,cam,gap,i,*[int(label.split("_")[1]) for label in ids])
                            assert tuple(v[k] for k in IDS)==actual
                            assert [attrs[i][k] for k in ("id1","id2")]==ids
                            tr=v["physical_time"]
                            rows.append(dict(**dict(zip(IDS,actual,strict=True)),jacobian=mode,solver=name,
                                n_acs=v["n_acs"],valid=v["valid"],truth=tr is not None,
                                rotation=tr["rotation"] if tr else np.nan,translation=tr["translation_axis"] if tr else np.nan,
                                n_inliers=v["n_inliers"],match_gpu=v["gpu"],match_ms=v["match_ms"],solver_ms=v["solver_ms"],
                                max_point_replay=attrs[i]["max_point_replay"],n_forward=attrs[i]["forward_count"],
                                n_inverse_fallback=attrs[i]["inverse_fallbacks"],model=json.dumps(v["model"])))
    return pd.DataFrame(rows), configs


def report(a):
    d,cfg=collect(a)
    assert d.groupby(IDS).truth.nunique().eq(1).all()
    assert d.groupby(IDS).n_acs.nunique().eq(1).all()
    assert d.groupby(IDS).size().eq(6).all()
    d["angle"]=d[["rotation","translation"]].max(axis=1)
    d["pipeline_ms"]=d.match_ms+d.solver_ms
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"configs.json").write_text(json.dumps(cfg,indent=2)+"\n")
    gs=d.query("solver=='gs'").pivot(index=IDS,columns="jacobian",values=["angle","n_inliers","model"])
    gs_agreement={"max_angle_abs_delta":float((gs.angle.original-gs.angle.corrected).abs().max()),
                  "different_model_count":int((gs.model.original!=gs.model.corrected).sum()),
                  "different_inlier_count":int((gs.n_inliers.original!=gs.n_inliers.corrected).sum()),
                  "pairs":len(gs),"max_point_replay":d.max_point_replay.max()}
    (out/"replay.json").write_text(json.dumps(gs_agreement,indent=2)+"\n")
    scores=[]
    for (seq,cam,gap,solver,mode),g in d.groupby(["sequence","camera","stride","solver","jacobian"]):
        eligible=g.query("truth")
        scores.append(dict(sequence=seq,camera=cam,stride=gap,solver=solver,jacobian=mode,pairs=len(eligible),
                      failures=int((~g.valid).sum()),**{f"auc{k}":auc(eligible.angle,k) for k in (5,10,20)}))
    s=pd.DataFrame(scores)
    s.to_csv(out/"scores.csv",index=False)
    result=[]
    for (cam,solver),g in s.groupby(["camera","solver"]):
        for k in (5,10,20):
            wide=g.groupby(["sequence","jacobian"])[f"auc{k}"].mean().unstack()
            change=wide.corrected-wide.original
            q=[np.nan,np.nan]
            if len(change)>1:
                idx=np.random.default_rng(248).integers(len(change),size=(5000,len(change)))
                q=np.quantile(change.to_numpy()[idx].mean(1),[.025,.975])
            result.append(dict(camera=cam,solver=solver,threshold=k,original=wide.original.mean(),
                corrected=wide.corrected.mean(),change=change.mean(),wins=int((change>0).sum()),n=len(change),lo=q[0],hi=q[1]))
    result=pd.DataFrame(result)
    result.to_csv(out/"contrasts.csv",index=False)
    d.groupby(["camera","solver","jacobian","match_gpu"])[["match_ms","solver_ms","pipeline_ms"]].median().to_csv(out/"timings.csv")
    fig,ax=plt.subplots(figsize=(6.8,3.4),layout="constrained")
    wide=s.query("camera=='cam1' and solver=='affine_lm'").pivot(index=["sequence","stride"],columns="jacobian",values="auc5")
    wide[["original","corrected"]].plot.bar(ax=ax,rot=0)
    ax.set(xlabel="Recording / stride",ylabel="Physical cam1 pose AUC@5°",ylim=(0,1))
    fig.savefig(out/"branch.png",dpi=160)
    print(gs_agreement)
    print(result.query("threshold==5").round(4).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequences",type=int,nargs="+",required=True)
    p.add_argument("--root",type=Path,default=Path("outputs"))
    p.add_argument("--output",type=Path,required=True)
    report(p.parse_args())
