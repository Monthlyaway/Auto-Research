"""Evaluate frozen models on the complete dynamic Bonn recording inventory."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fetch_bonn import DYNAMIC

KEYS = ["sequence", "source", "target"]
SUPPORT = ["source_time","target_time","source_depth_time","target_depth_time",
           "points","visible_points","motion_px"]
BASELINES = {
    "camflow": ["camflow","camflow_tracks"], "sea_native": ["sea_native","sea_native_plane"],
    "da3_sea": ["da3_large_1_1","da3_sea_pnp"], "disparity": ["disparity","disparity-89"]
}


def report(args):
    families = dict(BASELINES)
    if args.adapt:
        families["adapt"] = ["anchor_replay","synthetic_replay"] + [
            f"{name}-{suffix}" for name in ("finetune","scratch","global")
            for suffix in ("ensemble","23","47","89")]
    parts = []
    configs = {}
    for family, methods in families.items():
        folder = args.root / f"bonn-{family}-full"
        if (folder/"config.json").is_file():
            configs[family] = json.loads((folder/"config.json").read_text())
        for seq in DYNAMIC:
            d = pd.read_csv(folder/(seq+".csv"))
            assert set(d.method)==set(methods) and set(d.sequence)=={seq}
            assert np.isfinite(d.epe).all() and (d.points>0).all()
            assert d.visible_epe.notna().equals(d.visible_points.gt(0))
            parts.append(d)
    data = pd.concat(parts)
    anchor = data.query("method=='disparity'").set_index(KEYS).sort_index()
    assert anchor.index.is_unique and set(anchor.index.get_level_values("sequence"))==set(DYNAMIC)
    for name, g in data.groupby("method"):
        g = g.set_index(KEYS).sort_index()
        assert g.index.equals(anchor.index)
        np.testing.assert_allclose(g[SUPPORT], anchor[SUPPORT], atol=1e-8, rtol=0, equal_nan=True)
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    data.to_csv(out/"pairs_4090d.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    if args.adapt:
        replay = []
        wide = data.pivot(index=KEYS,columns="method",values="epe")
        for name, ref in [("anchor_replay","disparity"),("synthetic_replay","disparity-89")]:
            diff = (wide[name]-wide[ref]).abs()
            np.testing.assert_allclose(wide[name],wide[ref],atol=.003,rtol=1e-5)
            replay.append(dict(method=name,reference=ref,pairs=len(diff),max_abs=diff.max(),mean_abs=diff.mean()))
        pd.DataFrame(replay).to_csv(out/"replay.csv",index=False)
    s = data.groupby(["sequence","method"]).agg(epe=("epe","mean"),visible_epe=("visible_epe","mean"),
              pairs=("epe","size"),visible_pairs=("visible_epe","count"),motion_px=("motion_px","mean"),
              ms=("ms","median"),fallbacks=("fallback","sum")).reset_index()
    s.to_csv(out/"sequences.csv",index=False)
    summary = s.groupby("method")[["epe","visible_epe"]].mean()
    summary["pairs"] = s.groupby("method").pairs.sum()
    summary["visible_pairs"] = s.groupby("method").visible_pairs.sum()
    summary["median_ms_4090d"] = data.groupby("method").ms.median()
    summary.to_csv(out/"summary.csv")
    contrasts = []
    targets = ["disparity-89","da3_sea_pnp","camflow_tracks"] if not args.adapt else ["finetune-ensemble","scratch-ensemble","global-ensemble"]
    bases = ["disparity","camflow","sea_native_plane","da3_large_1_1","disparity-89"]
    for kind in ("epe","visible_epe"):
        values = s.pivot(index="sequence",columns="method",values=kind)
        assert not values.isna().any().any()
        rng = np.random.default_rng(931)
        ix = rng.integers(len(values),size=(5000,len(values)))
        for target in targets:
            for baseline in bases:
                if target==baseline:
                    continue
                delta = values[target]-values[baseline]
                ci = np.quantile(delta.to_numpy()[ix].mean(1),[.025,.975])
                contrasts.append(dict(metric=kind,method=target,baseline=baseline,change=delta.mean(),
                                      lower=ci[0],upper=ci[1],wins=(delta<0).sum(),recordings=len(delta)))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    (out/"config.json").write_text(json.dumps(dict(recordings=DYNAMIC,frame_gap=3,source_index_stride=4,
                                units="pixels",primary="mean of recording mean pair EPE",inputs=configs),indent=2)+"\n")
    target = targets[0]
    values = s.pivot(index="sequence",columns="method",values="epe")
    change = (values[target]-values.disparity).sort_values()
    fig,ax = plt.subplots(figsize=(7,5.3),layout="constrained")
    ax.barh(change.index,change,color=np.where(change<0,"#246b80","#ab6542"))
    ax.tick_params(axis="y",labelsize=7)
    ax.axvline(0,color="black",lw=.7)
    ax.set_xlabel(f"{target} minus disparity camera EPE (px)")
    fig.savefig(out/"recordings.png",dpi=160)
    print(summary.round(5).to_string())


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--adapt",action="store_true")
    report(p.parse_args())
