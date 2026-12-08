"""Compare camera-induced displacement on identical TUM RGB-D frame pairs."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tum import SPLITS


def summarize(args):
    rows = {}
    sequences = args.sequences or SPLITS[args.split]
    if not set(sequences) <= set(SPLITS[args.split]):
        raise ValueError(sequences)
    for folder in args.folders:
        for seq in sequences:
            with (folder / (seq + ".csv")).open() as f:
                for r in csv.DictReader(f):
                    key = (seq, int(r["gap"]), int(r["source"]), int(r["target"]))
                    if r["sequence"] != seq or key[2] + key[1] != key[3]:
                        raise ValueError(key)
                    if r["method"] in rows.setdefault(key, {}):
                        raise ValueError((key, r["method"]))
                    rows[key][r["method"]] = r
    methods = sorted(rows[min(rows)])
    for key, group in rows.items():
        if set(group) != set(methods):
            raise ValueError(("Unpaired predictions", key))
        for col in (
            "points",
            "visible_points",
            "motion_px",
            "source_time",
            "target_time",
        ):
            values = [float(r[col]) for r in group.values()]
            if not np.allclose(values, values[0], rtol=0, atol=1e-8):
                raise ValueError((key, col))
    base = args.base
    summaries = []
    for gap in (1, 3, 10):
        for metric in ("epe", "visible_epe"):
            means = []
            counts = []
            for seq in sequences:
                group = [r for (s, g, _, _), r in rows.items() if s == seq and gap == g]
                if not group:
                    raise ValueError((gap, seq))
                group = [r for r in group if r[base][metric] != ""]
                if not group or any(r[m][metric] == "" for r in group for m in methods):
                    raise ValueError(("Unpaired visible subset", gap, seq))
                values = np.array(
                    [[float(r[m][metric]) for m in methods] for r in group]
                )
                if not np.isfinite(values).all():
                    raise ValueError((gap, seq, metric))
                seq_means = values.mean(0)
                means.append(seq_means)
                counts.append(len(group))
                for m, val in zip(methods, seq_means):
                    summaries.append(
                        dict(
                            sequence=seq,
                            gap=gap,
                            metric=metric,
                            method=m,
                            pairs=len(group),
                            mean=val,
                            delta=val - seq_means[methods.index(base)],
                            lo="",
                            hi="",
                            median_ms=np.median([float(r[m]["ms"]) for r in group]),
                        )
                    )
            means = np.stack(means)
            change = means - means[:, [methods.index(base)]]
            rng = np.random.default_rng(20261209)
            draws = rng.integers(len(means), size=(5000, len(means)))
            lo, hi = np.percentile(change[draws].mean(1), [2.5, 97.5], axis=0)
            for i, m in enumerate(methods):
                summaries.append(
                    dict(
                        sequence="macro",
                        gap=gap,
                        metric=metric,
                        method=m,
                        pairs=sum(counts),
                        mean=means[:, i].mean(),
                        delta=change[:, i].mean(),
                        lo=lo[i] if len(means) > 1 else "",
                        hi=hi[i] if len(means) > 1 else "",
                        median_ms="",
                    )
                )
                if gap == 3 and metric == "epe":
                    print(
                        m,
                        sum(counts),
                        *np.round([means[:, i].mean(), change[:, i].mean()], 5),
                    )
            if args.split == "dev" and args.oracle and metric == "epe":
                vals = []
                for seq in sequences:
                    vals.append(
                        np.mean(
                            [
                                min(float(r[m][metric]) for m in args.oracle)
                                for (s, g, _, _), r in rows.items()
                                if s == seq and g == gap
                            ]
                        )
                    )
                print(
                    "Development pair-selection oracle", gap, args.oracle, np.mean(vals)
                )
    with args.output.open("w") as f:
        w = csv.DictWriter(f, fieldnames=summaries[0])
        w.writeheader()
        w.writerows(summaries)
    if args.plot:
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        for m in methods:
            if m == "zero":
                continue
            vals = [
                r["mean"]
                for r in summaries
                if r["gap"] == 3
                and r["metric"] == "epe"
                and r["method"] == m
                and r["sequence"] != "macro"
            ]
            ax.plot(sequences, vals, "o-", label=m)
        ax.set(ylabel="Camera-induced EPE (px)", title="Three-frame separation")
        ax.tick_params(axis="x", labelrotation=20)
        ax.legend(frameon=False, ncol=2, fontsize=8)
        ax.grid(axis="y", alpha=0.2)
        fig.savefig(args.plot, dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--split", choices=list(SPLITS), required=True)
    p.add_argument("--sequences", nargs="+")
    p.add_argument("--base", default="sea_native")
    p.add_argument("--oracle", nargs="+")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--plot", type=Path)
    summarize(p.parse_args())
