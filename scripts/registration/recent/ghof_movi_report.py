"""Compare frozen MOVi-E readouts with the complete public GHOF-Cam baseline table."""

import argparse
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ghof_final_report import paired_summary


def report(root, out):
    expected = [root / f"{k:03}.csv" for k in range(254)]
    if set(expected) != set(root.glob("*.csv")):
        raise ValueError("Incomplete GHOF-Cam run")
    raw = pd.concat(pd.read_csv(f) for f in expected)
    groups = pd.read_csv("results/ghof_label_geometry.csv")[
        ["sample", "category", "name", "component"]
    ]
    meta = json.loads((root / "config.json").read_text())
    if meta["smoke"] or set(meta["checkpoints"]) != {
        "spatial-89",
        "triangle-89",
        "disparity-89",
    }:
        raise ValueError("Unexpected frozen checkpoints")
    methods = set(meta["checkpoints"]) | {
        "dense",
        "plane",
        "disparity",
        "disparity_hull",
        "zero_hull",
    }
    keys = ["sample", "category"]
    row = raw.merge(groups, on=[*keys, "name"], validate="many_to_one")
    if (
        len(row) != 254 * len(methods)
        or set(row.method) != methods
        or row.duplicated([*keys, "method"]).any()
        or row.component.nunique() != 33
        or row.groupby(keys).mask_fraction.nunique().ne(1).any()
    ):
        raise ValueError("Incomplete, repeated or unpaired predictions")
    ref = pd.read_csv("results/ghof_generic_4090d.csv").query(
        'method in ["sea_native","sea_native_plane"]'
    )
    cam = pd.read_csv("results/ghof_camflow_5090.csv")
    tuned = pd.read_csv("results/camflow_gyro_adapt/ghof_4090d.csv")
    tuned["method"] = "tuned_" + tuned.method
    da3 = pd.read_csv("results/da3_ghof/pairs_4090d.csv.gz")
    full = pd.concat([raw, ref, cam, tuned, da3], ignore_index=True)
    stats, aud, categories = [], [], []
    for metric in ["epe", "valid_epe", "pme"]:
        p = full.pivot(index=keys, columns="method", values=metric)
        if len(p) != 254 or not np.isfinite(p).all().all():
            raise ValueError(metric)
        for m, cmp in [("dense", "sea_native"), ("plane", "sea_native_plane")]:
            diff = p[m] - p[cmp]
            aud.append(
                dict(
                    metric=metric,
                    method=m,
                    reference=cmp,
                    max_abs=diff.abs().max(),
                    macro_diff=diff.groupby(level="category").mean().mean(),
                )
            )
        for hull, sources in [
            ("zero_hull", ["triangle-89", "dense", "plane"]),
            ("disparity_hull", ["disparity-89", "dense", "plane", "disparity"]),
        ]:
            if any((p[hull] - p[s]).max() > 2e-5 for s in sources):
                raise ValueError(("Hull containment", metric, hull))
        categories.append(p.groupby(level="category").mean().assign(metric=metric))
        p = p.reset_index().merge(groups, on=keys, validate="one_to_one")
        for m in sorted(methods - {"dense", "plane"}):
            for compare in [
                "plane",
                "released",
                "tuned_released",
                "da3_sea_pnp",
                "disparity",
                "spatial-89",
                "triangle-89",
            ]:
                if m != compare:
                    stats.append(
                        dict(
                            metric=metric,
                            method=m,
                            comparator=compare,
                            **paired_summary(p, compare, m),
                        )
                    )
    out.mkdir(parents=True, exist_ok=True)
    row.to_csv(
        out / "pairs_5090.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(aud).to_csv(out / "replay.csv", index=False)
    shutil.copyfile(root / "config.json", out / "config.json")
    per_cat = pd.concat(categories).reset_index()
    per_cat.to_csv(out / "categories.csv", index=False)
    stats = pd.DataFrame(stats)
    stats.to_csv(out / "summary.csv", index=False)
    row.groupby("method").ms.median().dropna().to_csv(out / "timings_5090.csv")
    print(
        stats.query('metric=="epe" and comparator=="plane"')
        .round(4)
        .to_string(index=False)
    )
    fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    cat = per_cat.query('metric=="epe"').set_index("category")
    cat[
        [
            "plane",
            "disparity",
            "spatial-89",
            "triangle-89",
            "disparity-89",
            "disparity_hull",
        ]
    ].plot.bar(ax=ax)
    ax.set(ylabel="GHOF-Cam masked EPE (px)", xlabel="Scene condition")
    ax.tick_params(axis="x", labelrotation=0)
    ax.legend(fontsize=8, ncol=3, frameon=False)
    fig.savefig(out / "transfer.png", dpi=165)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path("outputs/ghof-movi-transfer-full")
    )
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    report(a.root, a.output)
