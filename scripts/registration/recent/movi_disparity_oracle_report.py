"""Pair the disparity convex-hull oracle with the archived MOVi-E validation oracles."""

import argparse
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def report(root, out):
    files = sorted((root / "validation-oracle").glob("*.csv"))
    d = pd.concat(pd.read_csv(f, dtype={"scene": str}) for f in files)
    d["subset"] = d.subset.replace({"tossed": "moving"})
    keys = ["scene", "subset"]
    p = d.pivot(index=keys, columns="method", values="epe")
    prev = pd.read_csv(
        "results/movi_plane_mean_oracle/scenes.csv.gz", dtype={"scene": str}
    ).pivot(index=keys, columns="method", values="epe")
    ids = json.loads((root / "validation/scenes.json").read_text())
    if (
        set(ids) != set(d.scene)
        or not p.index.equals(prev.index)
        or p.shape != (750, 7)
    ):
        raise ValueError("Incomplete oracle")
    for name, ref in [
        ("dense_plane_segment", "dense_plane_segment"),
        ("zero_triangle", "triangle"),
    ]:
        np.testing.assert_allclose(p[name], prev[ref], atol=1e-9, rtol=0)
    if (p.disparity_triangle - p.dense_plane_segment).max() > 1e-8:
        raise ValueError("Hull containment")
    p["plane_mean_triangle"] = prev.plane_mean_triangle
    rows = []
    for subset in p.index.unique("subset"):
        prime = p.xs(subset, level="subset")
        primary = prime.disparity_triangle
        draw = np.random.default_rng(2309).integers(len(prime), size=(5000, len(prime)))
        for name in prime:
            change = (primary - prime[name]).to_numpy()
            lo, hi = np.quantile(change[draw].mean(1), [0.025, 0.975])
            rows.append(
                dict(
                    subset=subset,
                    comparator=name,
                    scenes=len(prime),
                    epe=primary.mean(),
                    base=prime[name].mean(),
                    change=change.mean(),
                    lo=lo,
                    hi=hi,
                    wins=int((change < 0).sum()),
                )
            )
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(
        out / "scenes_4090d.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    shutil.copyfile(root / "validation/config.json", out / "config.json")
    stats = pd.DataFrame(rows)
    stats.to_csv(out / "summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.8, 3.6), layout="constrained")
    x = p.groupby(level="subset").mean()[
        ["dense_plane_segment", "zero_triangle", "flat_triangle", "disparity_triangle"]
    ]
    x.plot.bar(ax=ax, rot=0)
    ax.set(xlabel="", ylabel="Target-assisted lower bound on EPE (px)")
    ax.legend(
        ["Dense/plane", "Add zero", "Add flat refit", "Add disparity"], frameon=False
    )
    fig.savefig(out / "oracle.png", dpi=160)
    unique = d.drop_duplicates("scene")
    print(
        stats.query('comparator in ["zero_triangle","dense_plane_segment"]')
        .round(5)
        .to_string(index=False)
    )
    print(
        "fallbacks",
        unique.candidate_fallbacks.sum(),
        "median of scene-median candidate ms",
        unique.median_candidate_ms.median(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs/movi-disparity-edge"))
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    report(a.root, a.output)
