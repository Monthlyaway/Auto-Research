"""Verify complete clips, summarize temporal controls and plot where the error changes."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def report(folder, output):
    config = json.loads((folder / "config.json").read_text())
    n = {"validation": 250, "test": 999}[config["split"]]
    files = sorted(
        p for p in folder.glob("*.csv") if not p.name.endswith(".partial.csv")
    )
    if config["smoke"] or len(files) != n:
        raise ValueError("Incomplete clips")
    df = pd.concat(pd.read_csv(p, dtype={"scene": str}) for p in files)
    keys = ["scene", "frame", "subset"]
    groups = df.groupby(keys)
    if (
        len(groups) != n * 12 * 3
        or groups.size().ne(12).any()
        or groups.points.nunique().ne(1).any()
        or df.duplicated(keys + ["method"]).any()
        or df.epe.isna().ne(df.points.eq(0)).any()
        or not np.isfinite(df.epe.dropna()).all()
        or set(df.frame) != set(range(0, 24, 2))
    ):
        raise ValueError("Mismatched observations")
    output.mkdir(exist_ok=True, parents=True)
    compression = {"method": "gzip", "mtime": 0}
    df.to_csv(output / "pairs.csv.gz", index=False, compression=compression)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    g = (
        df.groupby(["scene", "subset", "method"])
        .agg(
            pairs=("epe", "count"),
            epe=("epe", "mean"),
            median_filter_ms=("median_filter_ms", "median"),
        )
        .reset_index()
    )
    summary = []
    fig, axs = plt.subplots(1, 3, figsize=(9.5, 3.6), layout="constrained")
    names = [
        "dense",
        "plane",
        "spatial_median5",
        "dense_center5",
        "spatial_89",
        "learned_center5",
    ]
    labels = [
        "Dense",
        "Plane",
        "Dense, spatial median",
        "Dense, time median",
        "Learned",
        "Learned, time median",
    ]
    for ax, subset in zip(axs, ["all", "background", "moving"]):
        h = g[(g.subset == subset) & (g.pairs > 0)]
        pivot = h.pivot(index="scene", columns="method", values="epe")
        if pivot.shape[1] != 12 or pivot.isna().any().any():
            raise ValueError(subset)
        if subset == "all" and config["split"] == "validation":
            archived = (
                pd.read_csv(
                    "results/movi_disagreement/validation_cpu_scenes.csv.gz",
                    dtype={"scene": str},
                )
                .query('subset=="all"')
                .pivot(index="scene", columns="model", values="epe")
            )
            for method, base in [
                ("dense", "dense"),
                ("plane", "plane"),
                ("spatial_89", "spatial-89"),
            ]:
                np.testing.assert_allclose(
                    pivot[method], archived.loc[pivot.index, base], atol=2e-6, rtol=1e-6
                )
        draw = np.random.default_rng(2309).integers(len(pivot), size=(5000, len(pivot)))
        for name in pivot:
            for base in ["dense", "spatial_89", "residual_center5"]:
                change = (pivot[name] - pivot[base]).to_numpy()
                lo, hi = np.percentile(change[draw].mean(1), [2.5, 97.5])
                summary.append(
                    dict(
                        subset=subset,
                        scenes=len(pivot),
                        method=name,
                        base=base,
                        epe=pivot[name].mean(),
                        base_epe=pivot[base].mean(),
                        change=change.mean(),
                        lo=lo,
                        hi=hi,
                        wins=int((change < 0).sum()),
                        median_filter_ms=h[h.method == name].median_filter_ms.median(
                            skipna=True
                        )
                        if h[h.method == name].median_filter_ms.notna().any()
                        else None,
                    )
                )
        ax.barh(
            np.arange(len(names)),
            pivot[names].mean().values,
            color=["#757575", "#757575", "#8bc4cf", "#41859d", "#dc9158", "#ac582e"],
        )
        ax.set_yticks(
            np.arange(len(names)), labels if subset == "all" else [""] * len(labels)
        )
        ax.invert_yaxis()
        ax.set(
            xlabel="Camera EPE (px)",
            title={
                "all": "All valid points",
                "background": "Background",
                "moving": "Tossed objects",
            }[subset],
        )
    fig.savefig(output / "temporal.png", dpi=165)
    s = pd.DataFrame(summary)
    s.to_csv(output / "summary.csv", index=False)
    print(
        s.query('subset=="all" and base=="spatial_89"')[
            ["method", "epe", "change", "lo", "hi", "wins"]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report(a.input, a.output)
