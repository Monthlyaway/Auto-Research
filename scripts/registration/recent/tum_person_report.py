"""Audit equal fit counts and evaluate semantic exclusion on complete camera fields."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tum import SPLITS


def report(split, dest):
    base = Path("outputs") / ("tum-person-" + split)
    d = pd.concat(pd.read_csv(base / (s + ".csv")) for s in SPLITS[split])
    ref = pd.read_csv(f"results/tum_relative_depth_{split}/pairs_4090d.csv.gz")
    keys = ["sequence", "source", "target"]
    meta = ["source_time", "target_time", "points"]
    pred = d.pivot(index=keys, columns=["depth", "fit_support"], values="epe")
    counts = d.pivot(index=keys, columns=["depth", "fit_support"], values="fit_points")
    if (
        pred.shape != ({"dev": 892, "test": 2313, "control": 345}[split], 9)
        or not np.isfinite(pred).all().all()
        or d.groupby(keys)[meta].nunique().ne(1).any().any()
        or (d.person_points + d.other_points != d.points).any()
    ):
        raise ValueError("Incomplete support or EPE")
    for depth, baseline in [
        ("sensor", "sea_sensor_invz"),
        ("pred", "sea_pred"),
        ("flat", "sea_flat"),
    ]:
        audit = ref[ref.method == baseline].set_index(keys).sort_index()
        same = (
            d[(d.depth == depth) & (d.fit_support == "all")]
            .set_index(keys)
            .sort_index()
        )
        if not same.index.equals(audit.index):
            raise ValueError("Unmatched archived rows")
        np.testing.assert_allclose(same[meta], audit[meta], rtol=0, atol=1e-8)
        np.testing.assert_allclose(same.epe, audit.epe, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(
            counts[depth, "outside_person"], counts[depth, "same_count"]
        )
    table = pred.groupby(level="sequence").mean()
    draw = np.random.default_rng(2309).integers(len(table), size=(5000, len(table)))
    records = []

    def add(depth, method, cmp, v, reference):
        delta = (v - reference).to_numpy()
        lo, hi = np.quantile(delta[draw].mean(axis=1), [0.025, 0.975])
        records.append(
            dict(
                split=split,
                depth=depth,
                method=method,
                comparator=cmp,
                pairs=len(pred),
                recordings=len(delta),
                mean=v.mean(),
                reference=reference.mean(),
                change=delta.mean(),
                lo=lo,
                hi=hi,
                wins=int((delta < 0).sum()),
                ties=int((delta == 0).sum()),
            )
        )

    for depth in ["flat", "pred", "sensor"]:
        for cmp in ["all", "same_count"]:
            add(
                depth,
                "outside_person",
                cmp,
                table[depth, "outside_person"],
                table[depth, cmp],
            )
    add(
        "interaction",
        "exclusion_effect_sensor",
        "exclusion_effect_pred",
        table["sensor", "outside_person"] - table["sensor", "all"],
        table["pred", "outside_person"] - table["pred", "all"],
    )
    dest.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(records)
    summary.to_csv(dest / "summary.csv", index=False)
    seq = (
        d.groupby(["sequence", "depth", "fit_support"])
        .agg(
            epe=("epe", "mean"),
            mask_fraction=("person_fraction", "mean"),
            fallbacks=("fallback", "sum"),
            mask_ms=("person_mask_ms", "median"),
            fit_ms=("fit_init_irls_ms", "median"),
        )
        .reset_index()
    )
    seq.to_csv(dest / "sequences.csv", index=False)
    d.to_csv(
        dest / "pairs_4090d.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    fig, ax = plt.subplots(figsize=(7.6, 3.6), layout="constrained")
    for depth in ["flat", "pred", "sensor"]:
        ax.plot(
            table[depth, "outside_person"] - table[depth, "all"],
            np.arange(len(table)),
            "o",
            label=depth,
        )
    ax.axvline(0, color=".6", lw=0.7)
    ax.set(
        yticks=np.arange(len(table)),
        yticklabels=table.index,
        xlabel="EPE change after excluding predicted people from fit (px)",
    )
    ax.legend(frameon=False)
    fig.savefig(dest / "exclusion.png", dpi=160)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    report(a.split, a.output)
