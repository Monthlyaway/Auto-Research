"""Compare equal-size and repeated-view geometry controls on identical captured targets."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KEYS=["sequence","source","target"]
SUPPORT=["source_time","target_time","points","visible_points"]


def report(a):
    folder=Path("outputs")/("tum-da3-context-"+a.split)
    d=pd.concat(pd.read_csv(p) for p in sorted(folder.glob("*.csv")))
    cfg=json.loads((folder/"config.json").read_text())
    assert cfg["split"]==a.split and not cfg["smoke"]
    if a.split=="dev":
        comparison=pd.read_csv("results/tum_dev_pairs.csv.gz").query("gap==3")
        ref=comparison.pivot(index=KEYS,columns="method",values="epe")
        replay=comparison.query("method=='da3_sea_pnp'").set_index(KEYS).sort_index()
        ref["disparity"]=pd.read_csv("results/tum_relative_depth_dev/pairs_4090d.csv.gz").query("method=='sea_pred'").set_index(KEYS).epe
    else:
        replay=pd.read_csv("results/tum_adapt/pairs.csv.gz").query("split==@a.split").set_index(KEYS).sort_index()
        ref=replay[["da3_large_1_1","da3_sea_pnp","disparity","camflow"]]
    assert len(d.method.unique())==6
    for method,g in d.groupby("method"):
        g=g.set_index(KEYS).sort_index()
        assert g.index.equals(replay.index) and np.isfinite(g.epe).all()
        np.testing.assert_allclose(g[SUPPORT],replay[SUPPORT],atol=1e-7,rtol=0)
        if method.startswith("repeat"):
            assert (g.unique_images==2).all()
    wide=d.pivot(index=KEYS,columns="method",values="epe").join(ref)
    seq=wide.groupby("sequence").mean()
    rng=np.random.default_rng(408)
    ix=rng.integers(len(seq),size=(5000,len(seq)))
    comparisons=[]
    for kind in ["direct","pnp"]:
        method="neighbors_"+kind
        for name in ["two_"+kind,"repeat_"+kind,"disparity"]:
            change=seq[method]-seq[name]
            lo,hi=np.quantile(change.to_numpy()[ix].mean(1),[.025,.975])
            comparisons.append(dict(method=method,baseline=name,epe=seq[method].mean(),base=seq[name].mean(),
                                    change=change.mean(),lo=lo,hi=hi,wins=(change<0).sum()))
    replay_scores=[]
    for method,name in [("two_direct","da3_large_1_1"),("two_pnp","da3_sea_pnp")]:
        delta=wide[method]-wide[name]
        replay_scores.append(dict(method=method,previous=name,max_abs=delta.abs().max(),
                                  macro_delta=delta.groupby("sequence").mean().mean()))
    out=Path("results")/("tum_da3_context_"+a.split)
    out.mkdir(exist_ok=True)
    pd.DataFrame(comparisons).to_csv(out/"contrasts.csv",index=False)
    seq.to_csv(out/"sequences.csv")
    pd.DataFrame(replay_scores).to_csv(out/"replay.csv",index=False)
    d.groupby("method").method_ms.median().to_csv(out/"latency_5090.csv")
    d.to_csv(out/"pairs_5090.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"config.json").write_text(json.dumps(cfg,indent=2)+"\n")
    fig,ax=plt.subplots(figsize=(6,3.2),layout="constrained")
    cols=["two_direct","repeat_direct","neighbors_direct","two_pnp","repeat_pnp","neighbors_pnp"]
    for s,r in seq.iterrows():
        ax.plot(range(6),r[cols],marker="o",linewidth=.8,label=s)
    ax.set_xticks(range(6),["2","6 repeated","6 neighbors"]*2,rotation=18)
    ax.set_xlabel("Left: released DA3 pose. Right: SEA-track PnP.")
    ax.set_ylabel("Camera endpoint error (px)")
    if len(seq)<=4: ax.legend(fontsize=7)
    fig.savefig(out/"context.png",dpi=160)
    print(pd.DataFrame(comparisons).round(5).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=["dev","test","control"],required=True)
    report(p.parse_args())
