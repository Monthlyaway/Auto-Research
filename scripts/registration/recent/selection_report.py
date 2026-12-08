"""Aggregate dense/plane decisions on paired, complete development partitions."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def report(args):
    rows = pd.concat(
        [
            pd.read_csv(f, dtype={"sequence": str})
            for f in sorted(args.folder.glob("*.csv"))
            if "partial" not in f.name
        ],
        ignore_index=True,
    )
    keys = ["category", "sequence", "pair", "metric"]
    data = rows.pivot(index=keys, columns="method", values="error").reset_index()
    methods = sorted(set(rows.method))
    if len(methods) != 10 or not np.isfinite(data[methods]).all().all():
        raise ValueError("Incomplete methods")
    summary = []
    for metric, group in data.groupby("metric"):
        group = group.copy()
        if args.dataset == "tum":
            expected = set()
            for file in Path("outputs/tum-label-dev").glob("*.csv"):
                ref = pd.read_csv(file).query("method=='zero' and gap==3")
                expected.update(
                    (file.stem, f"{a}-{b}") for a, b in zip(ref.source, ref.target)
                )
            count = 892
        else:
            ref = pd.read_csv("results/ca_sea_4090d.csv", dtype={"video": str}).query(
                "split=='dev' and method=='dense'"
            )
            expected = set(zip(ref.video, ref.pair))
            count = 1614
        if len(expected) != count or set(zip(group.sequence, group.pair)) != expected:
            raise ValueError(
                (
                    "Incomplete development pairs",
                    args.dataset,
                    len(group),
                    len(expected),
                )
            )
        # Each CA category averages frames. TUM first averages within sequence.
        unit = "category" if args.dataset == "ca" else "sequence"
        means = group.groupby(unit)[methods].mean()
        for m in methods:
            summary.append(
                dict(
                    dataset=args.dataset,
                    metric=metric,
                    unit="macro",
                    method=m,
                    pairs=len(group),
                    mean=means[m].mean(),
                    delta_dense=(means[m] - means.dense).mean(),
                    delta_plane=(means[m] - means.plane).mean(),
                )
            )
            for label, row in means.iterrows():
                summary.append(
                    dict(
                        dataset=args.dataset,
                        metric=metric,
                        unit=label,
                        method=m,
                        pairs=(group[unit] == label).sum(),
                        mean=row[m],
                        delta_dense=row[m] - row.dense,
                        delta_plane=row[m] - row.plane,
                    )
                )
    result = pd.DataFrame(summary)
    result.to_csv(args.output, index=False)
    print(
        result[result.unit == "macro"][
            ["metric", "method", "mean", "delta_dense", "delta_plane"]
        ]
        .round(4)
        .to_string(index=False)
    )
    if args.plot:
        view = result[
            (result.unit != "macro")
            & result.metric.eq("epe" if args.dataset == "tum" else "pme")
        ]
        fig, ax = plt.subplots(figsize=(8.2, 3.9), layout="constrained")
        for m in [
            "dense",
            "plane",
            "half_blend",
            "log_scale_gt_0.1",
            "oracle_pair",
            "oracle_point",
        ]:
            s = view[view.method == m]
            ax.plot(s.unit, s["mean"], "o-", label=m)
        ax.set(ylabel="Error (px)")
        ax.tick_params(axis="x", labelrotation=15)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False, ncol=2, fontsize=8)
        fig.savefig(args.plot, dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["tum", "ca"])
    p.add_argument("folder", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--plot", type=Path)
    report(p.parse_args())
