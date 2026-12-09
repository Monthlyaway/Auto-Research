"""Compare readout-prior selection to the frozen priors on new generator seeds."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc


def report(a):
    assert int((a.root/"complete").read_text())==600
    rows=[]
    methods=("release_7ac","central","original_075","central_start_075","central_start_010","estimated")
    for t in range(50,150):
        for scale in (0.,.25,.5,1.,2.,4.):
            obj=json.loads((a.root/f"{t}_{scale:.2f}.json").read_text())
            assert (t,scale)==(obj["trial"],obj["readout"]) and [r["method"] for r in obj["rows"]]==list(methods)
            for r in obj["rows"]:
                rows.append(dict(trial=t,seed=12345+t,readout=scale,scene_sha=obj["scene_sha"],release_ms=obj["solver_ms"],
                                 prior=obj["selected"].get("scale"),pixel_scale=obj["selected"].get("pixel_scale"),
                                 selection_ms=obj["selected"].get("selection_ms"),**dict(r,model=json.dumps(r["model"]))))
    d=pd.DataFrame(rows)
    d["angle"]=d[["rotation","translation_axis"]].max(axis=1)
    assert np.isfinite(d.angle).all() and d.scene_sha.nunique()==600
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    d.to_csv(out/"trials.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"config.json").write_text((a.root/"config.json").read_text())
    ix=np.random.default_rng(248).integers(100,size=(5000,100))
    summary, contrasts=[],[]
    for scale,g in d.groupby("readout"):
        w=g.pivot(index="trial",columns="method",values="angle")
        w["oracle"]=w.min(axis=1)
        for threshold in (5,10,20):
            boot={}
            scores={}
            for method in w:
                errors=w[method].to_numpy()
                scores[method]=auc(errors,threshold)
                boot[method]=auc(errors[ix],threshold)
                summary.append(dict(readout=scale,threshold=threshold,method=method,auc=scores[method]))
            for method in ("estimated","central_start_010","original_075","oracle"):
                for ref in methods:
                    if method==ref:continue
                    lo,hi=np.quantile(boot[method]-boot[ref],[.025,.975])
                    contrasts.append(dict(readout=scale,threshold=threshold,method=method,baseline=ref,auc=scores[method],base=scores[ref],
                                          gain=scores[method]-scores[ref],lo=lo,hi=hi))
    s=pd.DataFrame(summary)
    s.to_csv(out/"scores.csv",index=False)
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    d.groupby(["readout","method"])[["refine_ms","release_ms","selection_ms"]].median().to_csv(out/"timing.csv")
    select=d.query("method=='estimated'").groupby("readout").prior.agg(
        scored="count",selected_zero=lambda s:s.eq(0).sum(),median="median",p90=lambda s:s.quantile(.90))
    select.to_csv(out/"selection.csv")
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    s[s.threshold==5].pivot(index="readout",columns="method",values="auc").plot(ax=axes[0],marker="o",ms=3)
    axes[0].set(ylabel="Pose AUC@5°",xlabel="Generator readout scale")
    axes[0].legend(fontsize=7)
    axes[1].plot(select.index,100*select.selected_zero/select.scored,marker="o")
    axes[1].set(ylabel="Pairs assigned zero readout (%)",xlabel="Generator readout scale",ylim=(0,102))
    fig.savefig(out/"prior.png",dpi=165)
    print(s[s.threshold==5].pivot(index="readout",columns="method",values="auc").round(3).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs/rsvi-synthetic-scale/scale-fit"))
    p.add_argument("--output",type=Path,default=Path("results/rsvi_readout_scale_confirm"))
    report(p.parse_args())
