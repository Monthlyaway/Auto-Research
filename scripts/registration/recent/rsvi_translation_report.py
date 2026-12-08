"""Evaluate readout translation oracles on matched mocap and prediction support."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc
from rsvi_two_frame_report import IDS


def report(a):
    rows,diags,configs=[],[],{}
    for seq in a.sequences:
        for gap in (10,20):
            tag=f"seq{seq}/cam1/stride{gap}"
            folder=a.root/tag
            cfg=json.loads((folder/"config.json").read_text())
            configs[tag]=cfg
            expected=cfg["fit"]["extractor"]["pairs"]
            assert len(expected)==len(set(map(tuple,expected)))==100
            for i,ids in enumerate(expected):
                obj=json.loads((folder/f"{i:03d}.json").read_text())
                diag=obj["diagnostic"]
                keys=(seq,"cam1",gap,i,*[int(v.split("_")[1]) for v in ids])
                diags.append({**dict(zip(IDS,keys,strict=True)),**diag})
                assert {r["kind"] for r in obj["fits"]}=={"zero","parallel","known","shuffled"}
                for v in obj["fits"]:
                    assert tuple(v[k] for k in IDS)==keys
                    rows.append({**v,"truth_available":diag["truth_available"],"oracle_available":diag["oracle_available"]})
    d=pd.DataFrame(rows)
    g=pd.DataFrame(diags)
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    for frame,keys in [(d,("model","omega","objectives")),(g,("velocity","transverse_norm"))]:
        for col in keys:
            if col in frame:frame[col]=frame[col].map(lambda v:json.dumps(v) if isinstance(v,list) else "")
    d["angle"]=d[["rotation","translation_axis"]].max(axis=1)
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    g.to_csv(out/"geometry.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    cells=[]
    for (seq,gap,kind),v in d.groupby(["sequence","stride","kind"]):
        valid=v.query("truth_available and oracle_available")
        cells.append(dict(sequence=seq,stride=gap,kind=kind,pairs=len(v),scored=len(valid),
                          no_center_truth=int((~v.truth_available).sum()),
                          no_readout_truth=int((v.truth_available & ~v.oracle_available).sum()),
                          solver_failures=int((~valid.valid).sum()),fit_ms=valid.ms.median(),
                          median_rotation=valid.rotation.median(),median_axis=valid.translation_axis.median(),
                          **{f"auc{k}":auc(valid.angle,k) for k in (5,10,20)}))
    cells=pd.DataFrame(cells)
    cells.to_csv(out/"scores.csv",index=False)
    contrasts=[]
    for k in (5,10,20):
        wide=cells.groupby(["sequence","kind"])[f"auc{k}"].mean().unstack()
        for label in ("known","parallel","shuffled"):
            delta=wide[label]-wide.zero
            q=[np.nan,np.nan]
            if len(delta)>1:
                ix=np.random.default_rng(248).integers(len(delta),size=(5000,len(delta)))
                q=np.quantile(delta.to_numpy()[ix].mean(1),[.025,.975])
            contrasts.append(dict(kind=label,reference="zero",threshold=k,oracle=wide[label].mean(),
                         zero=wide.zero.mean(),change=delta.mean(),lo=q[0],hi=q[1],wins=int((delta>0).sum()),n=len(wide)))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    numeric=["zero_gt_sampson_px","known_gt_sampson_px","parallel_gt_sampson_px","baseline_m"]
    g.groupby(["sequence","stride"])[numeric].median().to_csv(out/"diagnostics.csv")
    summary=dict(n_selected=len(g),oracle_available=int(g.oracle_available.sum()),zero_replay_max=float(g.zero_model_replay_max.max()),
                 objective_replay_max=float(g.zero_objective_replay_abs.max()))
    (out/"replay.json").write_text(json.dumps(summary,indent=2)+"\n")
    wide=cells.pivot(index=["sequence","stride"],columns="kind",values="auc5")
    fig,ax=plt.subplots(figsize=(max(6,.55*len(wide)),3.4),layout="constrained")
    wide[["zero","parallel","known","shuffled"]].plot.bar(ax=ax,rot=0)
    ax.set(xlabel="Recording / stride",ylabel="Pose AUC@5°",ylim=(0,1))
    ax.legend(ncol=4,fontsize=8)
    fig.savefig(out/"oracle.png",dpi=160)
    print(wide.round(3).to_string(),summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--sequences",type=int,nargs="+",required=True)
    report(p.parse_args())
