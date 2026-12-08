"""Measure local Jacobian error and the resulting paired homography corner AUC."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import scenes
from rsvi_pose_report import auc


def run(root, output):
    output.mkdir(parents=True, exist_ok=True)
    parts, configs, scores, contrasts = [], {}, [], []
    for split in ("dev", "heldout"):
        folder = root / split
        configs[split] = json.loads((folder / "config.json").read_text())
        assert configs[split]["split"] == split and not configs[split]["smoke"]
        files = [folder / (s.name + ".csv") for s in scenes(split)]
        d = pd.concat(pd.read_csv(path) for path in files)
        groups = d.groupby(["scene", "frame", "zone"])
        assert groups.size().eq(5).all() and groups.points.nunique().eq(1).all()
        assert d.groupby("scene").size().eq(100).all()
        pairs = d.query("zone=='all'").set_index(["scene", "frame", "method"])
        assert pairs.index.is_unique and pairs.points.eq(500).all()
        corners = pairs.corner_px.unstack()
        baseline = pairs.base_corner_px.unstack()
        assert baseline.nunique(axis=1).eq(1).all()
        corners["point_consensus"] = baseline.iloc[:, 0]
        jac = d.query("zone=='inlier'").set_index(["scene", "frame", "method"]).median_frob.unstack()
        parts.append(d.assign(split=split))
        for group in ("all", "i", "v"):
            sample = corners if group == "all" else corners.loc[[s.startswith(group+"_") for s in corners.index.get_level_values("scene")]]
            names = sample.index.get_level_values("scene").unique()
            assert len(sample) == 5*len(names)
            rng = np.random.default_rng(849)
            ix = rng.integers(len(names), size=(5000, len(names)))
            boot = {}
            for name in sample:
                arr = sample[name].to_numpy().reshape(len(names), 5)
                assert np.isfinite(arr).all()
                row = dict(split=split, group=group, method=name, pairs=arr.size, scenes=len(names),
                           median_corner_px=np.median(arr))
                for k in (1, 3, 5):
                    row[f"auc{k}"] = 100*auc(arr.ravel(), k)
                    # Chunk the resamples to limit the working set.
                    boot[name,k] = np.concatenate([100*auc(arr[j].reshape(len(j),-1), k)
                                                   for j in np.array_split(ix, 10)])
                row["mean_pair_median_jac_error"] = jac.loc[sample.index, name].mean() if name in jac else np.nan
                scores.append(row)
            for method in ("branch", "forward", "oracle"):
                for base in ("released", "point_consensus"):
                    for k in (1, 3, 5):
                        change = 100*(auc(sample[method], k)-auc(sample[base], k))
                        ci = np.quantile(boot[method,k]-boot[base,k], [.025, .975])
                        contrasts.append(dict(split=split, group=group, method=method, baseline=base,
                                              threshold_px=k, delta_auc=change, lo=ci[0], hi=ci[1]))
    data = pd.concat(parts)
    summary = pd.DataFrame(scores)
    summary.to_csv(output/"scores.csv", index=False)
    pd.DataFrame(contrasts).to_csv(output/"contrasts.csv", index=False)
    info = data.groupby(["split","method","zone"]).agg(pairs=("points","size"), points=("points","sum"),
                mean_pair_median=("median_frob","mean"), mean_pair_q90=("q90_frob","mean"))
    info.to_csv(output/"jacobians.csv")
    poses = data.query("zone=='all' and method=='branch'")
    poses.groupby("split").agg(matcher_ms=("match_ms","median"), jacobians_ms=("correct_ms","median"),
                              inverse_fallbacks=("inverse_fallbacks","sum")).to_csv(output/"timing_5090.csv")
    data.to_csv(output/"pairs.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    (output/"configs.json").write_text(json.dumps(configs, indent=2)+"\n")
    fig, axes = plt.subplots(1,2, figsize=(8,3.2), layout="constrained")
    info.loc["heldout"].mean_pair_median.unstack()[["inlier_forward","inlier_backward"]].plot.bar(ax=axes[0],rot=25)
    axes[0].set(ylabel="Mean pair-median Jacobian error", xlabel="")
    axes[0].legend(["Forward","Backward"],fontsize=8)
    s = summary.query("split=='heldout' and group=='all'").set_index("method")
    s.auc1.sort_values().plot.barh(ax=axes[1])
    axes[1].set(xlabel="Corner AUC@1 px (%)", ylabel="")
    fig.savefig(output/"jacobian_and_pose.png",dpi=170)
    print(s.round(4).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs/rsvi-affines"))
    p.add_argument("--output",type=Path,default=Path("results/rsvi_affine_hpatches"))
    a = p.parse_args()
    run(a.root, a.output)
