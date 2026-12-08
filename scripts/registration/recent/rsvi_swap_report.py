"""Compare fixed-source target replacements with an exact sparse replay."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc
from rsvi_two_frame_report import IDS


def report(a):
    rows,configs=[],{}
    for seq in a.sequences:
        for gap in (10,20):
            tag=f"seq{seq}/cam1/stride{gap}"
            cfg=json.loads((a.root/tag/"config.json").read_text())
            configs[tag]=cfg
            expected=cfg["sampling"]["sparse"]["pairs"]
            assert len(expected)==100 and expected==cfg["sampling"]["dense"]["pairs"]
            for i,ids in enumerate(expected):
                values=json.loads((a.root/tag/f"{i:03d}.json").read_text())
                keys=(seq,"cam1",gap,i,*[int(v.split("_")[1]) for v in ids])
                assert len(values)==len({r["method"] for r in values})==12
                assert len({r["truth_available"] for r in values})==1
                for row in values:
                    assert tuple(row[k] for k in IDS)==keys
                    if row["replay_abs"] is not None:assert row["replay_abs"]<=1e-7
                    for key in ("model","omega"):
                        if key in row:row[key]=json.dumps(row[key])
                    rows.append(row)
    d=pd.DataFrame(rows)
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    d["angle"]=d[["rotation","translation_axis"]].max(axis=1)
    d["both_match_ms"]=d.warp_ms+d.sparse_match_ms
    d["sum_ms"]=d.both_match_ms+d.initial_solver_ms+d.fit_ms
    d.loc[d.method.str.startswith("sparse_original"),"sum_ms"]-=d.warp_ms
    d["accept_fraction"]=d.gate_count/d.sparse_count.clip(lower=1)
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    cells=[]
    for (seq,gap,method),g in d.groupby(["sequence","stride","method"]):
        truth=g.query("truth_available")
        cells.append(dict(sequence=seq,stride=gap,method=method,pairs=len(g),scored=len(truth),failures=int((~g.valid).sum()),
            accept_median=g.accept_fraction.median(),shift_median_px=g.median_shift_px.median(),
            **{f"auc{k}":auc(truth.angle,k) for k in (5,10,20)}))
    cells=pd.DataFrame(cells)
    cells.to_csv(out/"scores.csv",index=False)
    contrasts=[]
    for k in (5,10,20):
        w=cells.groupby(["sequence","method"])[f"auc{k}"].mean().unstack()
        for name in w:
            base="sparse_original_"+name.rsplit("_",1)[1]
            delta=w[name]-w[base]
            q=[np.nan,np.nan]
            if len(delta)>1:
                ix=np.random.default_rng(248).integers(len(delta),size=(5000,len(delta)))
                q=np.quantile(delta.to_numpy()[ix].mean(1),[.025,.975])
            contrasts.append(dict(method=name,baseline=base,threshold=k,auc=w[name].mean(),reference_auc=w[base].mean(),
                change=delta.mean(),wins=int((delta>0).sum()),recordings=len(w),lo=q[0],hi=q[1]))
    c=pd.DataFrame(contrasts)
    c.to_csv(out/"contrasts.csv",index=False)
    d.groupby(["method","sparse_gpu","warp_gpu"])[["sparse_match_ms","warp_ms","initial_solver_ms","fit_ms","sum_ms"]].median().to_csv(out/"timing.csv")
    wide=cells.pivot(index=["sequence","stride"],columns="method",values="auc5")
    fig,ax=plt.subplots(figsize=(7.6,3.5),layout="constrained")
    wide[["sparse_original_physical","gated_physical","dense_at_sparse_physical","dense_at_dense_physical","dense_original_physical"]].plot.bar(ax=ax,rot=0)
    ax.set(xlabel="Recording / stride",ylabel="Pose AUC@5°",ylim=(0,1))
    ax.legend(fontsize=7,ncol=2)
    fig.savefig(out/"swap.png",dpi=160)
    print(c.query("threshold==5")[["method","auc","change"]].round(3).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequences",type=int,nargs="+",required=True)
    p.add_argument("--root",type=Path,default=Path("outputs/rsvi-swap-fit"))
    p.add_argument("--output",type=Path,required=True)
    report(p.parse_args())
