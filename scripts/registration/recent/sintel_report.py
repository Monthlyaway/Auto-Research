"""Score paired image renderings at identical camera targets and point support."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KEY=["sequence","source","target","view","subset"]
root=Path("outputs/sintel-edge")
out=Path("results/sintel_transfer")


def read(name):
    files=sorted((root/name).glob("*.csv"))
    if len(files)!=23 or any("partial" in f.name for f in files):
        raise ValueError(name)
    return pd.concat(map(pd.read_csv,files),ignore_index=True)


def report():
    out.mkdir(exist_ok=True)
    methods={}
    replay=[]
    cfg={}
    for family in ["blend","camflow","da3","variants","disparity"]:
        tag=f"sintel-{family}-full"
        cfg[family]=json.loads((root/tag/"config.json").read_text())
        d=read(tag)
        for name,g in d.groupby("method"):
            g=g.set_index(KEY).sort_index()
            if len(g)!=1041*6 or not g.index.is_unique or not g.epe.isna().equals(g.points==0):
                raise ValueError((family,name))
            if "plane" in methods and not g.points.equals(methods["plane"].points):
                raise ValueError((family,name,"support"))
            # Difference in predicted fields must be equal in both render orders.
            np.testing.assert_allclose(g.xs("clean",level="view").render_delta,
                                       g.xs("final",level="view").render_delta,atol=0,rtol=0,equal_nan=True)
            same={"dense_replay":"dense","plane_replay":"plane"}.get(name,name)
            if same in methods:
                base=methods[same]
                diff=(base.epe-g.epe).abs()
                replay.append(dict(family=family,method=name,baseline=same,max_abs=diff.max(),mean_abs=diff.mean()))
                continue
            methods[name]=g
    d=pd.concat(methods.values()).reset_index()
    if d.loc[d.subset=="all","epe"].isna().any():
        raise ValueError("empty frame")
    scores=d.groupby(["sequence","view","subset","method"],as_index=False).agg(
        epe=("epe","mean"),render_delta=("render_delta","mean"),support_pairs=("epe","count"),points=("points","sum"))
    indices=np.random.default_rng(2908)
    comparisons=[]
    for (view,sub),part in scores.groupby(["view","subset"]):
        for metric in ["epe","render_delta"]:
            wide=part.pivot(index="sequence",columns="method",values=metric)
            for name in wide:
                for baseline in ["plane","spatial-89","exact_train_scalar"]:
                    if baseline==name: continue
                    a=wide[[baseline,name]].dropna()
                    delta=a[name]-a[baseline]
                    draw=indices.integers(len(delta),size=(5000,len(delta)))
                    lo,hi=np.quantile(delta.to_numpy()[draw].mean(1),[.025,.975])
                    comparisons.append(dict(view=view,subset=sub,metric=metric,method=name,baseline=baseline,
                                            sequences=len(a),value=a[name].mean(),base=a[baseline].mean(),
                                            change=delta.mean(),lo=lo,hi=hi,wins=(delta<0).sum()))
    contrasts=pd.DataFrame(comparisons)
    contrasts.to_csv(out/"contrasts.csv",index=False)
    scores.to_csv(out/"sequences.csv",index=False)
    d.to_csv(out/"pairs_4090d.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    d.query("subset=='all'").groupby(["view","method"]).ms.median().to_csv(out/"latency_4090d.csv")
    pd.DataFrame(replay).to_csv(out/"replay.csv",index=False)
    g=read("sintel-geometry-audit")
    assert len(g)==1041*3 and g.groupby(["sequence","frame"]).points.nunique().eq(1).all()
    g.to_csv(out/"geometry_pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    g.groupby(["convention","sequence"])[["within_0p1","within_1","median","points"]].mean().to_csv(out/"geometry_sequences.csv")
    (out/"configs.json").write_text(json.dumps(cfg,indent=2)+"\n")
    tab=scores.groupby(["view","subset","method"]).epe.mean().unstack("method")
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.4),layout="constrained")
    names=["plane","spatial-89","disagreement_cut","disparity","disparity-89"]
    for view,ax in zip(["clean","final"],axes):
        tab.loc[view,names].rename(index={"all":"All","motion_residual_gt1":"> 1 px","motion_residual_le1":"≤ 1 px"}).plot.bar(ax=ax,rot=0,legend=False)
        ax.set(xlabel="Observed-flow discrepancy",ylabel="Camera EPE (px)",title=view)
    axes[1].legend(fontsize=7)
    fig.savefig(out/"render_transfer.png",dpi=165)
    print(tab[names].round(4).to_string())
    print(contrasts.query("method=='spatial-89' and baseline=='plane' and metric=='epe'")[["view","subset","change","lo","hi"]].round(4))
    print(pd.DataFrame(replay).round(5).to_string(index=False))


if __name__=="__main__":
    report()
