"""Replay the benchmark's own 7-AC poses and fit the frozen two-image alternatives."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from openloris_office import digest, freeze
from rsvi_pose_report import auc
from rsvi_two_frame import bearings, refine

METHODS = ("ac_rs_7direct","gs_5pt","dai_20pt","dai_44pt")
K = np.array([[500.,0.,320.],[0.,500.,240.],[0.,0.,1.]])


def error(model, truth):
    if model is None:
        return 180.,180.
    r, t = model[:3], model[3]/np.linalg.norm(model[3])
    cos = (np.trace(truth[:3].T@r)-1)/2
    return np.rad2deg(np.arccos(np.clip([cos,abs(t@truth[3]/np.linalg.norm(truth[3]))],-1.,1.)))


def fit(a):
    out = a.root/"refit"
    out.mkdir(exist_ok=True)
    freeze(out/"config.json",dict(source=digest(Path(__file__)),refine=digest(Path(refine.__code__.co_filename)),
           build=Path("artifacts/rsvi-synthetic/manifest.sha256").read_text(),calibration=K.tolist(),seed=12345))
    rows=[]
    file=a.root/"ac_rs_7direct"/f"{a.trial}.csv"
    df=pd.read_csv(file)
    assert len(df)==31 and set(df.trial)=={a.trial}
    for v in df.itertuples():
        path=a.root/"scenes"/v.experiment/f"{v.param_value:.6f}-{a.trial}.txt"
        with path.open() as f:
            n,m=map(int,f.readline().split())
            assert m in (0,8)
            truth=np.loadtxt(f,max_rows=4).reshape(4,3)
            model=np.loadtxt(f,max_rows=m).reshape(m,3) if m else None
            ac=np.loadtxt(f)
        assert ac.shape==(n,12) and np.isfinite(ac).all()
        np.testing.assert_allclose(error(model,truth),[v.R_err_deg,v.t_err_deg],atol=1.e-5,rtol=1.e-5)
        for name,rows_used in (("central",np.zeros((n,2))),("physical",ac[:,4:6])):
            start=perf_counter()
            est,w=refine(model[:4],bearings(ac[:,:2]),bearings(ac[:,2:4]),rows_used,K) if model is not None else (None,{})
            ms=(perf_counter()-start)*1000
            r,t=error(est,truth)
            scale=v.param_value if v.experiment=="increasing_rs" else .5
            true_w=scale*np.array([[.02,-.01,.015],[-.01,.02,-.005]])
            true_v=scale*np.array([[.1,-.05,.2],[-.08,.15,-.1]])
            rows.append(dict(experiment=v.experiment,param_name=v.param_name,param_value=v.param_value,trial=a.trial,
                      seed=12345+a.trial,method=name,R_err_deg=r,t_err_deg=t,time_ms=v.time_ms+ms,refine_ms=ms,
                      omega_err=np.linalg.norm(np.asarray(w["omega"])-true_w) if est is not None else 99.,
                      v_err=np.linalg.norm(true_v) if est is not None else 99.,
                      valid=est is not None,truth=truth.tolist(),model=est.tolist() if est is not None else None,
                      start_model=model.tolist() if model is not None else None,omega=w.get("omega"),
                      scene_sha=digest(path),correspondences=n))
    tmp=out/f"{a.trial}.partial"
    tmp.write_text(json.dumps(rows,allow_nan=False)+"\n")
    tmp.replace(out/f"{a.trial}.json")


def report(a):
    parts=[]
    for t in range(50):
        rows=json.loads((a.root/"refit"/f"{t}.json").read_text())
        parts.append(pd.DataFrame(rows))
        for method in METHODS:
            d=pd.read_csv(a.root/method/f"{t}.csv")
            assert len(d)==31 and set(d.trial)=={t} and set(d.method)=={method}
            d["valid"]=d.inlier_count>=5
            parts.append(d)
    cols=["experiment","param_value","trial"]
    d=pd.concat(parts,ignore_index=True)
    assert (d.groupby(cols).method.nunique()==6).all() and len(d)==50*31*6
    d["angle"]=d[["R_err_deg","t_err_deg"]].max(axis=1)
    for k in ("truth","model","start_model","omega"):
        d[k]=d[k].apply(lambda x: json.dumps(x) if isinstance(x,list) else "")
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    d.to_csv(out/"trials.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"config.json").write_text((a.root/"refit/config.json").read_text())
    cells=[]
    for (sweep,v,method),g in d.groupby(["experiment","param_value","method"]):
        cells.append(dict(sweep=sweep,value=v,method=method,trials=len(g),failures=(~g.valid).sum(),
                       **{f"auc{k}":auc(g.angle,k) for k in (5,10,20)},median_rotation=g.R_err_deg.median(),
                       median_translation_axis=g.t_err_deg.median(),median_omega_error=g.omega_err.median(),
                       median_v_error=g.v_err.median(),median_ms=g.time_ms.median()))
    s=pd.DataFrame(cells)
    s.to_csv(out/"sweeps.csv",index=False)
    comparisons=[]
    for (sweep,v),g in d.groupby(["experiment","param_value"]):
        w=g.pivot(index="trial",columns="method",values="angle")
        ix=np.random.default_rng(248).integers(len(w),size=(5000,len(w)))
        for base in METHODS+("central",):
            for k in (5,10,20):
                ref=w[base].to_numpy()
                target=w.physical.to_numpy()
                delta=auc(target[ix],k)-auc(ref[ix],k)
                ci=np.quantile(delta,[.025,.975])
                comparisons.append(dict(sweep=sweep,value=v,baseline=base,threshold=k,gain=auc(target,k)-auc(ref,k),
                                        lo=ci[0],hi=ci[1],wins=(target<ref).sum(),trials=len(w)))
    pd.DataFrame(comparisons).to_csv(out/"contrasts.csv",index=False)
    fig,axes=plt.subplots(2,3,figsize=(12,6),layout="constrained")
    for ax,(sweep,g) in zip(axes.flat,s.groupby("sweep")):
        g.pivot(index="value",columns="method",values="auc5").plot(marker=".",ax=ax,legend=False)
        ax.set(xlabel=sweep.removeprefix("increasing_"),ylabel="Pose AUC@5°",ylim=(0,1))
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(),loc="center")
    fig.savefig(out/"sweeps.png",dpi=155)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["fit","report"])
    p.add_argument("--trial",type=int,choices=range(50))
    p.add_argument("--root",type=Path,default=Path("outputs/rsvi-synthetic-release"))
    p.add_argument("--output",type=Path,default=Path("results/rsvi_synthetic_release"))
    a=p.parse_args()
    if a.stage=="fit":fit(a)
    else:report(a)
