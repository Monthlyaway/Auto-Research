"""Audit identical support and compute paired model effects for two TUM target definitions."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tum import SPLITS


def report(a):
    keys = ["sequence", "source", "target"]
    counts = ["original_points", "common_points"]
    times = ["source_time", "target_time"]
    labels = (
        pd.read_csv("results/tum_row_targets/pairs.csv.gz")
        .query('zone=="all" and split==@a.split')
        .set_index(keys)
        .sort_index()
    )
    methods = [
        "dense",
        "plane",
        "sea_flat",
        "sea_pred",
        "spatial-89",
        "triangle-89",
        "da3_large_1_1",
        "da3_sea_pnp",
    ]
    allrows = []
    for family in ["sea", "da3"]:
        folder = Path("outputs") / f"tum-row-score-{family}-{a.split}"
        allrows.extend(
            pd.read_csv(folder / (name + ".csv")) for name in SPLITS[a.split]
        )
    d = pd.concat(allrows)
    ref = (
        pd.read_csv(f"results/tum_relative_depth_{a.split}/pairs_4090d.csv.gz")
        .query('method in ["sea_flat","sea_pred"]')
        .pivot(index=keys, columns="method", values="epe")
    )
    old = (
        pd.read_csv(
            "results/tum_dev_pairs.csv.gz"
            if a.split == "dev"
            else f"results/tum_confirm_{a.split}/pair_predictions.csv.gz"
        )
        .query("gap==3")
        .pivot(index=keys, columns="method", values="epe")
    )
    ref = ref.join(
        old[["da3_large_1_1", "da3_sea_pnp", "sea_native", "sea_native_plane"]].rename(
            columns={"sea_native": "dense", "sea_native_plane": "plane"}
        ),
        validate="one_to_one",
    )
    if a.split != "dev":
        prior = (
            pd.read_csv("results/movi_variants_tum/pairs_5090.csv.gz")
            .query('split==@a.split and method in ["spatial-89","triangle-89"]')
            .pivot(index=keys, columns="method", values="epe")
        )
        ref = ref.join(prior, validate="one_to_one")
    observed = d.pivot(index=keys, columns="method", values="original_full")
    if (
        not labels.index.equals(observed.index)
        or not observed.index.equals(ref.index)
        or set(observed) != set(methods)
        or not np.isfinite(observed).all().all()
        or d.groupby(keys)[times + counts].nunique().ne(1).any().any()
    ):
        raise ValueError("Incomplete paired replay")
    first = d.query('method=="sea_pred"').set_index(keys).sort_index()
    np.testing.assert_array_equal(
        labels[["global_points", "common_points"]], first[counts]
    )
    np.testing.assert_allclose(labels[times], first[times], atol=1e-8, rtol=0)
    # Replays include different hardware and RANSAC initialization sensitivity.
    audit = (observed[ref.columns] - ref).abs().agg(["mean", "median", "max"]).T
    original_change = (
        (observed[ref.columns] - ref).groupby(level="sequence").mean().mean()
    )
    audit["macro_signed_change"] = original_change
    if (original_change.abs() > 0.02).any():
        raise ValueError(("Original target replay differs", audit))
    a.output.mkdir(parents=True, exist_ok=True)
    audit.to_csv(a.output / "replay.csv")
    targets = ["global_epe", "row_epe"]
    seq = d.groupby(["sequence", "method"])[targets].mean()
    pair = d.set_index(keys + ["method"])
    bound = (
        pair.row_epe.sub(pair.global_epe)
        .abs()
        .unstack("method")
        .subtract(labels.target_shift_px, axis=0)
    )
    if not np.isfinite(d[targets]).all().all() or bound.max().max() > 1e-8:
        raise ValueError("Violates paired triangle inequality")
    draw = np.random.default_rng(2309).integers(
        len(SPLITS[a.split]), size=(5000, len(SPLITS[a.split]))
    )
    stats = []
    for m in methods:
        v = seq.xs(m, level="method")
        for cmp in ["sea_flat", "sea_pred", "da3_sea_pnp", "plane", "spatial-89"]:
            base = seq.xs(cmp, level="method")
            delta = v - base
            effect = delta.row_epe - delta.global_epe
            row = {
                "split": a.split,
                "method": m,
                "comparator": cmp,
                "pairs": len(observed),
                "sequences": len(v),
            }
            for key, vals in {
                "global_effect": delta.global_epe,
                "row_effect": delta.row_epe,
                "interaction": effect,
            }.items():
                lo, hi = np.quantile(vals.to_numpy()[draw].mean(1), [0.025, 0.975])
                row.update({key: vals.mean(), key + "_lo": lo, key + "_hi": hi})
            stats.append(row)
    summary = pd.DataFrame(stats)
    summary.to_csv(a.output / "contrasts.csv", index=False)
    seq.to_csv(a.output / "sequences.csv")
    avg = seq.groupby(level="method").mean()
    avg.to_csv(a.output / "summary.csv")
    d.to_csv(
        a.output / "pairs_5090.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    fig, ax = plt.subplots(figsize=(6.7, 3.7), layout="constrained")
    for m in methods:
        x = avg.loc[m, targets].to_numpy()
        ax.plot(x, [m, m], color=".65", lw=1.4)
    ax.scatter(avg.global_epe, avg.index, label="Published time", s=32)
    ax.scatter(avg.row_epe, avg.index, label="24 ms readout", marker="x", s=32)
    ax.set(xlabel="Camera EPE on identical pixel support (px)")
    ax.legend(frameon=False)
    fig.savefig(a.output / "paired_epe.png", dpi=160)
    print(avg.round(4).to_string())
    print(
        summary.query('method=="sea_pred" and comparator=="da3_sea_pnp"')
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--output", type=Path, required=True)
    report(p.parse_args())
