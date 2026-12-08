"""Confirm shared-input perspective pose fits against the fixed TUM disparity anchor."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KEYS=["sequence","source","target"]
SUPPORT=["points","visible_points","source_time","target_time"]


def report(a):
    recorded=pd.read_csv("results/tum_adapt/pairs.csv.gz").query("split==@a.split").set_index(KEYS).sort_index()
    assert (len(recorded),recorded.index.unique("sequence").size)=={"test":(2313,8),"control":(345,2)}[a.split]
    folder=Path("outputs")/("madpose-large-"+a.split)
    d=pd.concat(pd.read_csv(folder/f"{s}.csv") for s in recorded.index.unique("sequence"))
    if set(d.method)!={"sea_pnp","lg_pnp","sea_calibrated","lg_calibrated"}:
        raise ValueError(folder)
    for method,g in d.groupby("method"):
        g=g.set_index(KEYS).sort_index()
        assert g.index.equals(recorded.index) and np.isfinite(g.epe).all()
        np.testing.assert_allclose(g[SUPPORT],recorded[SUPPORT],atol=1e-7,rtol=0)
    wide=d.pivot(index=KEYS,columns="method",values="epe").join(recorded[["disparity","da3_sea_pnp","camflow"]])
    seq=wide.groupby("sequence").mean()
    rng=np.random.default_rng(2309)
    draws=rng.integers(len(seq),size=(5000,len(seq)))
    comparisons=[]
    for method in sorted(d.method.unique()):
        for base in (["disparity",method.split("_")[0]+"_pnp"] if method.endswith("calibrated") else ["disparity"]):
            delta=seq[method]-seq[base]
            lo,hi=np.quantile(delta.to_numpy()[draws].mean(1),[.025,.975])
            comparisons.append(dict(method=method,baseline=base,epe=seq[method].mean(),base=seq[base].mean(),
                                    delta=delta.mean(),lo=lo,hi=hi,wins=(delta<0).sum()))
    out=Path("results")/("tum_pose_solvers_"+a.split)
    out.mkdir(exist_ok=True)
    pd.DataFrame(comparisons).to_csv(out/"contrasts.csv",index=False)
    seq.to_csv(out/"sequences.csv")
    d["input_ms"]=d.depth_ms+d.matcher_ms
    d.groupby("method").agg(fallbacks=("fallback","sum"),behind_pairs=("behind",lambda x:(x>0).sum()),
                            behind_points=("behind","sum"),max_epe=("epe","max"),median_epe=("epe","median"),
                            median_rot=("rotation_deg","median"),median_trans=("translation_axis_deg","median"),
                            median_input_ms=("input_ms","median"),median_solve_ms=("solve_ms","median")).to_csv(out/"diagnostics.csv")
    cfg=json.loads((Path("outputs")/("madpose-input-large-"+a.split)/"config.json").read_text())
    cfg.update(solve_sha=sha256(Path("scripts/registration/recent/tum_madpose.py").read_bytes()).hexdigest(),
               pairs=len(recorded),kinds=["pnp","calibrated"],split=a.split)
    (out/"config.json").write_text(json.dumps(cfg,indent=2)+"\n")
    d.to_csv(out/"pairs_5090.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    fig,ax=plt.subplots(figsize=(6.4,3.3),layout="constrained")
    x=np.geomspace(.1,40.,120)
    for name in ["disparity","lg_pnp","lg_calibrated","sea_pnp","sea_calibrated"]:
        ax.plot(x,[(wide[name]<=v).groupby("sequence").mean().mean() for v in x],label=name)
    ax.set(xscale="log",xlabel="Pair camera EPE threshold (px)",ylabel="Recording-macro fraction")
    ax.legend(fontsize=8)
    fig.savefig(out/"error_cdf.png",dpi=160)
    print(pd.DataFrame(comparisons).round(5).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=["test","control"],required=True)
    report(p.parse_args())
