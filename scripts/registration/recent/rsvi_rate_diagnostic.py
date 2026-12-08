"""Relate paired pose differences to measured variation in endpoint angular velocity."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from rsvi_pose_report import auc
from rsvi_two_frame_report import IDS


def pair_rates(paths):
    d = pd.concat([pd.read_csv(p/"pairs.csv.gz") for p in paths],ignore_index=True)
    d = d.query("camera=='cam1' and truth_available and method in ['gyro_rates','physical','7ac_affine_lm']")
    assert not d.duplicated(IDS+["method"]).any()
    groups = {name:v.set_index(IDS).sort_index() for name,v in d.groupby("method")}
    z, fitted, baseline = [groups[k] for k in ("gyro_rates","physical","7ac_affine_lm")]
    assert z.index.equals(fitted.index) and z.index.equals(baseline.index)
    ok = z.valid & fitted.valid
    a = np.asarray([json.loads(s) for s in z.loc[ok,"omega"]])
    estimate = np.asarray([json.loads(s) for s in fitted.loc[ok,"model"]])
    rotation = Rotation.from_matrix(estimate[:,:3])
    duration = (fitted.loc[ok].index.get_level_values("target_ns").to_numpy() -
                fitted.loc[ok].index.get_level_values("source_ns").to_numpy())*1e-9
    constant = rotation.as_rotvec() * (.0301810688/duration[:,None])
    # The direction of log(R) is invariant under that same central rotation.
    mismatch = np.linalg.norm(a-constant[:,None], axis=2).mean(1)
    delta = np.linalg.norm(a[:,1]-rotation.apply(a[:,0]),axis=1)
    out = pd.DataFrame(dict(physical=fitted.angle,baseline=baseline.angle,valid=fitted.valid))
    out.loc[ok,"gyro_difference_rad"] = delta
    out.loc[ok,"constant_rate_discrepancy_rad"] = mismatch
    return out.reset_index()


def run(a):
    sets = [("RoMa","rsvi_two_frame_dev","rsvi_two_frame_confirm"),
            ("RoMa v2","rsvi_romav2_two_frame_dev","rsvi_romav2_confirm")]
    rows, stats, cutoffs = [],[],{}
    for family,dev,test in sets:
        d = pair_rates([a.root/dev,a.root/test])
        d["matcher"]=family
        d["split"]=np.where(d.sequence<=2,"dev","confirmation")
        rows.append(d)
        for feature in ("gyro_difference_rad","constant_rate_discrepancy_rad"):
            train=d.loc[d.sequence<=2,feature].dropna()
            lo,hi=np.quantile(train,[1/3,2/3])
            cutoffs[family+"/"+feature]=[float(lo),float(hi)]
            d[feature+"_bin"]=pd.cut(d[feature],[-np.inf,lo,hi,np.inf],labels=["low","middle","high"])
            for (split,band),g in d.groupby(["split",feature+"_bin"],observed=True):
                # Use identical recording weights for both methods within a bin.
                cells=[]
                for (seq,gap),cell in g.groupby(["sequence","stride"]):
                    cells.append(dict(sequence=seq,stride=gap,physical=auc(cell.physical,5),baseline=auc(cell.baseline,5),n=len(cell)))
                per_seq=pd.DataFrame(cells).groupby("sequence")[["physical","baseline"]].mean()
                delta=per_seq.physical-per_seq.baseline
                ix=np.random.default_rng(248).integers(len(delta),size=(5000,len(delta)))
                ci=np.quantile(delta.to_numpy()[ix].mean(1),[.025,.975])
                stats.append(dict(matcher=family,feature=feature,split=split,band=band,pairs=len(g),cells=len(cells),
                                  recordings=len(delta),median_rad=g[feature].median(),physical=per_seq.physical.mean(),
                                  baseline=per_seq.baseline.mean(),change=delta.mean(),lo=ci[0],hi=ci[1],
                                  pooled_physical=auc(g.physical,5),pooled_baseline=auc(g.baseline,5)))
    a.output.mkdir(parents=True,exist_ok=True)
    pd.concat(rows,ignore_index=True).to_csv(a.output/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    scores=pd.DataFrame(stats)
    scores.to_csv(a.output/"strata.csv",index=False)
    (a.output/"dev_cutoffs.json").write_text(json.dumps(cutoffs,indent=2)+"\n")
    fig,axes=plt.subplots(1,2,figsize=(8,3.5),sharey=True,layout="constrained")
    for ax,(family,_,_) in zip(axes,sets,strict=True):
        p=scores.query("matcher==@family and split=='confirmation' and feature=='gyro_difference_rad'").set_index("band")
        p.loc[["low","middle","high"],["baseline","physical"]].plot.bar(ax=ax,rot=0)
        ax.legend(["7-AC affine LM","Independent endpoint rates"],fontsize=7)
        ax.set(title=family,xlabel="Endpoint gyro difference",ylabel="Pose AUC@5°",ylim=(0,1))
    fig.savefig(a.output/"motion.png",dpi=170)
    print(scores.query("split=='confirmation'")[["matcher","feature","band","pairs","recordings","change"]].round(3).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("results"))
    p.add_argument("--output",type=Path,default=Path("results/rsvi_gyro_strata"))
    run(p.parse_args())
