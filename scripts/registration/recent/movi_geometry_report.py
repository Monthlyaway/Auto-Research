"""Compare both DA3 decoders and flow fits on the same MOVi-E scene partitions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

METHODS = {"da3_large_1_1", "da3_sea_pnp", "da3_ray_large_1_1", "da3_ray_sea_pnp"}


def run(args):
    shards, scenes = {"validation": (64, 250), "test": (256, 999)}[args.split]
    parts = []
    for head in ("camera", "ray"):
        folder = args.root / f"movi-depth-{args.split}-{head}"
        files = sorted(folder.glob(f"*-of-{shards:05d}.csv"))
        if len(files) != shards:
            raise ValueError(("Missing geometry shards", folder, len(files)))
        parts.extend(pd.read_csv(path, dtype={"scene": str}) for path in files)
    d = pd.concat(parts, ignore_index=True)
    keys = ["scene", "frame", "target"]
    if (
        set(d.method) != METHODS
        or d.duplicated(keys + ["method"]).any()
        or d.scene.nunique() != scenes
        or len(d) != scenes * 12 * len(METHODS)
        or not d.target.eq(d.frame + 1).all()
        or set(d.frame) != set(range(0, 24, 2))
    ):
        raise ValueError("Unmatched predictions")
    groups = d.groupby(keys)
    if not groups.size().eq(len(METHODS)).all():
        raise ValueError("Unpaired records")
    args.output.mkdir(parents=True, exist_ok=True)
    compression = {"method": "gzip", "mtime": 0}
    d.to_csv(args.output / "pairs.csv.gz", index=False, compression=compression)
    timing = d.groupby("method").agg(
        pairs=("frame", "size"),
        fallback=("fallback", "sum"),
        median_ms=("ms", "median"),
        p95_ms=("ms", lambda x: x.quantile(0.95)),
    )
    timing.assign(gpu="RTX 4090 D").to_csv(args.output / "timing.csv")
    comp = pd.read_csv(args.scene_table, dtype={"scene": str})
    if args.split == "validation":
        comp = comp[
            comp.method.isin(
                ["sea_native", "sea_native_plane", "depth_sea_pnp", "instance_oracle"]
            )
        ]
    metrics = []
    scene_rows = []
    for subset in ["all", "moving", "background"]:
        count = subset + "_points"
        if groups[count].nunique().ne(1).any():
            raise ValueError(count)
        vals = d[subset + "_epe"]
        if vals.isna().ne(d[count] == 0).any() or not np.isfinite(vals.dropna()).all():
            raise ValueError(subset)
        geom = (
            d.groupby(["scene", "method"])[subset + "_epe"]
            .agg(pairs="count", epe="mean")
            .reset_index()
        )
        table = pd.concat(
            [geom, comp.loc[comp.subset == subset, ["scene", "method", "pairs", "epe"]]]
        )
        scene_rows.append(table.assign(subset=subset))
        paired = table.pivot(index="scene", columns="method", values="epe")
        counts = table.pivot(index="scene", columns="method", values="pairs")
        if (
            len(paired) != scenes
            or counts.isna().any().any()
            or counts.nunique(axis=1).ne(1).any()
            or (subset == "all" and counts.ne(12).any().any())
        ):
            raise ValueError("Scoring coverage differs")
        paired = paired[counts.iloc[:, 0] > 0]
        rng = np.random.default_rng(20261209)
        draws = rng.integers(len(paired), size=(5000, len(paired)))
        for method in sorted(METHODS):
            for base in paired:
                if method == base:
                    continue
                diff = (paired[method] - paired[base]).to_numpy()
                low, high = np.percentile(diff[draws].mean(1), [2.5, 97.5])
                metrics.append(
                    dict(
                        subset=subset,
                        scenes=len(paired),
                        method=method,
                        base=base,
                        epe=paired[method].mean(),
                        base_epe=paired[base].mean(),
                        change=diff.mean(),
                        lo=low,
                        hi=high,
                        wins=int((diff < 0).sum()),
                    )
                )
    scenes = pd.concat(scene_rows, ignore_index=True)
    scenes.to_csv(args.output / "scenes.csv.gz", index=False, compression=compression)
    pd.DataFrame(metrics).to_csv(args.output / "comparisons.csv", index=False)
    table = scenes.groupby(["subset", "method"]).epe.mean().unstack(level=0)
    print(table.round(5).to_string())
    fig, ax = plt.subplots(figsize=(7.4, 3.7), layout="constrained")
    table[["all", "moving", "background"]].T.plot.bar(ax=ax)
    ax.set(xlabel="", ylabel="Camera displacement EPE (px)")
    ax.tick_params(axis="x", labelrotation=0)
    ax.legend(fontsize=7, ncol=2, frameon=False)
    fig.savefig(args.output / "depth.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["test", "validation"], required=True)
    p.add_argument("--root", type=Path, default=Path("outputs"))
    p.add_argument("--scene-table", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
