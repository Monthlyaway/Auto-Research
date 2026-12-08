"""Compare the frozen geometry models with sequence-level uncertainty on TUM."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tum import SPLITS


def report(args):
    tables = []
    for family in args.families:
        for seq in SPLITS[args.split]:
            path = Path("outputs") / f"tum-{family}-{args.split}" / (seq + ".csv")
            block = pd.read_csv(path)
            if not block.sequence.eq(seq).all():
                raise ValueError(path)
            block["hardware"] = {
                "label": "CPU",
                "da3": "RTX 5090",
                "sea_native": "RTX 4090 D",
                "camflow": "RTX 4090 D",
            }[family]
            tables.append(block)
    all_rows = pd.concat(tables, ignore_index=True)
    keys = ["sequence", "gap", "source", "target"]
    meta = ["source_time", "target_time", "points", "visible_points", "motion_px"]
    if all_rows.duplicated(keys + ["method"]).any():
        raise ValueError("Duplicate measurement")
    if all_rows.groupby(keys)[meta].nunique().ne(1).any().any():
        raise ValueError("Unmatched scoring geometry")
    d = all_rows.pivot(index=keys, columns="method", values="epe")
    if not np.isfinite(d).all().all():
        raise ValueError("Incomplete predictions")
    counts = d.groupby(level="gap").size().to_dict()
    if (
        counts
        != {"test": {1: 4620, 3: 2313, 10: 828}, "control": {1: 692, 3: 345, 10: 123}}[
            args.split
        ]
    ):
        raise ValueError(counts)
    controls = [
        "da3_large_1_1",
        "sea_native",
        "sea_native_plane",
        "sea_native_sensor_pnp",
        "zero",
    ]
    if "camflow" in d:
        controls += ["camflow", "camflow_tracks"]
    results = []
    for metric in ["epe", "visible_epe"]:
        p = all_rows.pivot(index=keys, columns="method", values=metric)
        if (p.isna().any(axis=1) != p.isna().all(axis=1)).any():
            raise ValueError("Visibility mismatch")
        p = p.dropna()
        for gap, block in p.groupby(level="gap"):
            s = block.groupby(level="sequence").mean()
            if set(s.index) != set(SPLITS[args.split]):
                raise ValueError("Missing sequences")
            rng = np.random.default_rng(20261209)
            draw = rng.integers(len(s), size=(5000, len(s)))
            for b in controls:
                v = (s.da3_sea_pnp - s[b]).to_numpy()
                lo, hi = np.percentile(v[draw].mean(axis=1), [2.5, 97.5])
                results.append(
                    dict(
                        split=args.split,
                        gap=gap,
                        metric=metric,
                        pairs=len(block),
                        sequences=len(s),
                        comparator=b,
                        base=s[b].mean(),
                        pnp=s.da3_sea_pnp.mean(),
                        change=v.mean(),
                        lo=lo,
                        hi=hi,
                        wins=int((v < 0).sum()),
                    )
                )
    q = pd.DataFrame(results)
    args.output.mkdir(exist_ok=True, parents=True)
    q.to_csv(args.output / "paired_comparisons.csv", index=False)
    all_rows.to_csv(
        args.output / "pair_predictions.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    scores = d.xs(3, level="gap").groupby(level="sequence").mean()
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    positions = np.arange(len(scores))
    for offset, col, label in [
        (-0.14, "da3_large_1_1", "Direct DA3"),
        (0.14, "sea_native_plane", "SEA-RAFT homography"),
    ]:
        delta = scores.da3_sea_pnp - scores[col]
        ax.scatter(delta, positions + offset, label=label)
    ax.axvline(0, color="0.4", linewidth=1)
    ax.set(
        xlabel="DA3 depth + SEA pose fit minus comparator EPE (px)",
        yticks=positions,
        yticklabels=scores.index,
    )
    ax.grid(axis="x", alpha=0.2)
    ax.legend(frameon=False)
    fig.savefig(args.output / "sequence_effects.png", dpi=180)
    plt.close(fig)
    print(q.query('gap==3 and metric=="epe"').round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["test", "control"], required=True)
    p.add_argument(
        "--families", nargs="+", default=["label", "sea_native", "da3", "camflow"]
    )
    p.add_argument("--output", type=Path, required=True)
    report(p.parse_args())
