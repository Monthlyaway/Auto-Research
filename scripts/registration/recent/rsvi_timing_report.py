"""Paired row-timing contrasts, retaining synchronized time blocks within recordings."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def block_interval(x):
    n = len(x)
    rng = np.random.default_rng(912)
    starts = rng.integers(n, size=(5000, (n+11)//12))
    indices = ((starts[:,:,None] + np.arange(12)) % n).reshape(5000,-1)[:,:n]
    return np.quantile(x[indices].mean(1), [.025,.975])


def run(a):
    configs = [json.loads((a.root/f"seq{i}.json").read_text()) for i in a.sequences]
    d = pd.concat(pd.read_csv(a.root/f"seq{i}.csv") for i in a.sequences)
    a.output.mkdir(parents=True, exist_ok=True)
    summary, contrasts = [], []
    for (seq,zone), part in d.groupby(["sequence","zone"]):
        wide = part.pivot(index="source",columns=["camera","model"], values="median_px").sort_index()
        for cam in ["cam0","cam1"]:
            rows = part[part.camera==cam]
            if (rows.groupby("source").tracks.nunique()!=1).any() or (rows.groupby("source").size()!=5).any():
                raise ValueError((seq,zone,cam))
        joint = wide.dropna()
        if zone=="all" and len(joint)!=len(wide):
            raise ValueError((seq,zone))
        for (cam,model), vals in wide.items():
            summary.append(dict(sequence=seq,zone=zone,camera=cam,model=model,
                                pairs=vals.count(),mean_pair_median=vals.mean()))
        for name,p,q in [("nominal_center","nominal","center"),("nominal_zero","nominal","zero"),
                         ("reverse_nominal","reverse","nominal"),("double_nominal","double","nominal")]:
            ds = {c: (joint[c,p]-joint[c,q]).values for c in ["cam0","cam1"]}
            for cam,x in {**ds,"cam1_minus_cam0":ds["cam1"]-ds["cam0"]}.items():
                lo,hi=block_interval(x)
                contrasts.append(dict(sequence=seq,zone=zone,camera=cam,contrast=name,pairs=len(x),
                                      change=x.mean(),lo=lo,hi=hi))
    scores = pd.DataFrame(summary)
    changes = pd.DataFrame(contrasts)
    scores.to_csv(a.output/"scores.csv",index=False)
    changes.to_csv(a.output/"contrasts.csv",index=False)
    aggregates=[]
    for label,subset in (("all",changes),("recordings_3_to_10",changes[changes.sequence>=3])):
        for (zone,cam,contrast),g in subset.groupby(["zone","camera","contrast"]):
            vals=g.change.to_numpy()
            q=[np.nan,np.nan]
            if len(vals)>1:
                ix=np.random.default_rng(248).integers(len(vals),size=(5000,len(vals)))
                q=np.quantile(vals[ix].mean(1),[.025,.975])
            aggregates.append(dict(split=label,zone=zone,camera=cam,contrast=contrast,recordings=len(vals),
                                   pairs=g.pairs.sum(),mean=vals.mean(),lo=q[0],hi=q[1],negative=int((vals<0).sum())))
    pd.DataFrame(aggregates).to_csv(a.output/"recording_contrasts.csv",index=False)
    d.to_csv(a.output/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (a.output/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    fig, axes=plt.subplots(1,2,figsize=(8,3.5),sharey=True,layout="constrained")
    for ax,cam in zip(axes,["cam0","cam1"]):
        s=scores.query("zone=='all' and camera==@cam").pivot(index="model",columns="sequence",values="mean_pair_median")
        s.loc[["zero","center","nominal","reverse","double"]].plot(ax=ax,marker="o",legend=False,linewidth=1)
        ax.tick_params(axis="x",labelrotation=22)
        ax.set_title(cam+(" global shutter" if cam=="cam0" else " rolling shutter"))
        ax.set_xlabel("Exposure timing model")
    axes[0].set_ylabel("Mean pair-median Sampson distance (px)")
    if len(configs)<=3:
        axes[1].legend(title="Recording",fontsize=8)
    fig.savefig(a.output/"timing.png",dpi=170)
    print(changes.query("zone=='all' and contrast=='nominal_center'").round(5).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs/rsvi-epipolar-full"))
    p.add_argument("--sequences",type=int,nargs="+",required=True)
    p.add_argument("--output",type=Path,required=True)
    run(p.parse_args())
