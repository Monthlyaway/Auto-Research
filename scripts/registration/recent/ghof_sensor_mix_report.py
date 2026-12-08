"""Evaluate RGB and gyro fusion on original GHOF-Cam mask and homography targets."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ghof_final_report import paired_summary


def report():
    root=Path("outputs/ghof-sensor-mix-v2-full")
    out=Path("results/ghof_sensor_mix")
    out.mkdir(exist_ok=True)
    d=pd.concat(pd.read_csv(root/f"{i:03d}.csv") for i in range(254))
    keys=["sample","category","name"]
    prior=pd.read_csv("results/ghof_movi_transfer/pairs_5090.csv.gz").query("method=='plane'").set_index(keys).sort_index()
    gyroplus=pd.read_csv("results/ghof_final/gyroflowplus_cpu.csv").query("split=='clean'").set_index(keys).sort_index()
    controls=pd.read_csv("results/ghof_scene_overlap.csv").set_index(["sample","category"])
    d=d.join(controls.component,on=["sample","category"],validate="many_to_one")
    if any(len(g)!=254 or not g.set_index(keys).sort_index().index.equals(prior.index) for _,g in d.groupby("method")):
        raise ValueError("incomplete method")
    for _,g in gyroplus.groupby("method"):
        assert g.index.equals(prior.index)
    assert len(d.method.unique())==7 and len(d.category.unique())==5
    np.testing.assert_allclose(d.epe,d.valid_epe*d.mask_fraction,atol=3e-6)
    stats=[]
    replay=[]
    for metric,gyro_metric in [("epe","static_mask_epe"),("valid_epe","valid_static_epe"),("pme","pme")]:
        wide=d.pivot(index=keys,columns="method",values=metric).sort_index()
        assert np.isfinite(wide).all().all()
        assert (wide.point_oracle <= wide.pair_oracle+1e-5).all()
        assert (wide.pair_oracle <= wide[["rgb_plane","gyro","half","observed_weight"]].min(axis=1)+1e-5).all()
        delta=wide.rgb_plane-prior[metric]
        replay.append(dict(metric=metric,max_abs=delta.abs().max(),macro_change=delta.groupby("category").mean().mean()))
        for name,g in gyroplus.groupby("method"):
            wide[name]=g[gyro_metric]
        wide=wide.join(prior.component).reset_index()
        for name in list(d.method.unique())+list(gyroplus.method.unique()):
            for base in ["rgb_plane","gyro","gyroflowplus","gyroflowplus_homo"]:
                if name!=base:
                    stats.append(dict(metric=metric,method=name,baseline=base,**paired_summary(wide,base,name)))
    s=pd.DataFrame(stats)
    s.to_csv(out/"contrasts.csv",index=False)
    pd.DataFrame(replay).to_csv(out/"replay.csv",index=False)
    d.groupby(["category","method"])[["epe","pme","valid_epe"]].mean().to_csv(out/"categories.csv")
    d.groupby("method").ms.median().to_csv(out/"timings_5090.csv")
    d.to_csv(out/"pairs_5090.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"config.json").write_text((root/"config.json").read_text())
    m=d.groupby(["category","method"]).epe.mean().unstack()
    fig,ax=plt.subplots(figsize=(7,3.3),layout="constrained")
    m[["rgb_plane","half","observed_weight","pair_oracle","point_oracle"]].plot.bar(ax=ax,rot=0,width=.8)
    ax.legend(["SEA plane","50:50","Track weight","Pair oracle","Pixel oracle"],fontsize=8,ncol=3)
    ax.set(xlabel="",ylabel="Masked endpoint error (px)")
    fig.savefig(out/"category_fusion.png",dpi=165)
    print(s.query("metric=='epe' and baseline=='rgb_plane'")[["method","value","change","lo","hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    report()
