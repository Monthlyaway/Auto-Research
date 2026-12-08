"""Report paired effects on the frozen camera-motion evaluations."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def compare(table, groups, units, metric, base, other):
    # Within each stratum, resample all observations from a video together.
    means, draws = [], []
    rng = np.random.default_rng(20261209)
    for g in sorted(set(groups)):
        idx = np.flatnonzero(groups == g)
        by_unit = np.unique(units[idx], return_inverse=True)[1]
        count = np.bincount(by_unit)
        values = table[idx]
        sums = np.stack([np.bincount(by_unit, weights=v) for v in values.T], axis=1)
        picks = rng.integers(len(count), size=(5000, len(count)))
        draws.append(sums[picks].sum(axis=1) / count[picks].sum(axis=1, keepdims=True))
        means.append(values.mean(axis=0))
    a, b = np.mean(means, axis=0)
    delta = np.mean(draws, axis=0)
    lo, hi = np.percentile(delta[:, 1] - delta[:, 0], [2.5, 97.5])
    print(
        f"{metric:22} {base} {a:.5f}  {other} {b:.5f}  change {b - a:+.5f} [{lo:+.5f}, {hi:+.5f}]"
    )
    return np.array(means)


def paired(rows, keycols, column, baseline, method):
    output = {}
    for r in rows:
        if r["method"] in (baseline, method):
            k = tuple(r[c] for c in keycols)
            if r["method"] in output.setdefault(k, {}):
                raise ValueError(("Repeated row", k))
            output[k][r["method"]] = float(r[column])
    keys = sorted(output)
    if any(set(output[k]) != {baseline, method} for k in keys):
        raise ValueError("Missing paired measurement")
    a = np.array([[output[k][m] for m in (baseline, method)] for k in keys])
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite metric")
    return keys, a


def ghof(rows, plot):
    results = {}
    methods = sorted({r["method"] for r in rows} - {"released"})
    for m in methods:
        for col in ("epe", "pme", "valid_epe"):
            if col not in rows[0]:
                continue
            keys, a = paired(rows, ("category", "sample"), col, "released", m)
            group, ids = np.array(keys).T
            if len(set(ids)) != 254 or len(keys) != 254 or len(set(group)) != 5:
                raise ValueError("Incomplete GHOF-Cam")
            means = compare(a, group, ids, col, "released", m)
            print(dict(zip(sorted(set(group)), means.round(4).tolist())))
            results[col, m] = means
    print(
        "Median milliseconds",
        {
            m: np.median([float(r["ms"]) for r in rows if r["method"] == m])
            for m in ["released", *methods]
        },
    )
    if plot:
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), layout="constrained")
        for ax, col, title in zip(
            axes, ["epe", "pme"], ["Masked optical flow", "Upper-half homography"]
        ):
            base, tracks = results[col, "tracks"].T
            y = np.arange(len(base))
            ax.hlines(y, base, tracks, color="0.7", linewidth=2)
            ax.scatter(base, y, label="CamFlow", color="0.3")
            ax.scatter(tracks, y, label="+ tracks", marker="D", color="#087e8b")
            ax.set_yticks(y, sorted(set(group)))
            ax.set(
                xlim=(0, max(base.max(), tracks.max()) * 1.07),
                xlabel="Mean error (px)",
                title=title,
            )
            ax.grid(axis="x", alpha=0.22)
        axes[0].legend(frameon=False)
        fig.savefig(plot, dpi=180)
        plt.close(fig)


def ca(rows):
    methods = {r["method"] for r in rows}
    base, method = ("dense", "plane") if "dense" in methods else ("released", "tracks")
    if methods != {base, method}:
        raise ValueError(methods)
    for name in ("all", "test"):
        subset = [r for r in rows if name == "all" or r["split"] == name]
        for col in ("min_direction_px", "error_px"):
            keys, a = paired(
                subset, ("group", "video", "pair"), col, base, method
            )
            group, videos, _ = np.array(keys).T
            if (len(keys), len(set(videos))) != (
                (4200, 33) if name == "all" else (2586, 23)
            ):
                raise ValueError("Incomplete CA-Homo")
            print(name, sorted(set(group)))
            print(
                compare(a, group, videos, col, base, method).round(4).tolist()
            )
        print(
            name,
            "median ms",
            {
                m: np.median([float(r["ms"]) for r in subset if r["method"] == m])
                for m in (base, method)
            },
        )


def davis(rows):
    for cond in ("same_motion", "moving_foreground"):
        subset = [r for r in rows if r["condition"] == cond]
        methods = sorted({r["method"] for r in subset})
        base = next(m for m in ("released", "saved_base", "dense") if m in methods)
        for method in methods:
            if method == base:
                continue
            keys, a = paired(subset, ("video", "frame"), "error_px", base, method)
            videos, _ = np.array(keys).T
            if len(keys) != 300 or np.any(
                np.unique(videos, return_counts=True)[1] != 10
            ):
                raise ValueError("Incomplete DAVIS")
            compare(a, np.zeros(len(keys)), videos, cond, base, method)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", choices=["ghof", "ca", "davis"])
    p.add_argument("file", type=Path)
    p.add_argument("--plot", type=Path)
    args = p.parse_args()
    with args.file.open() as stream:
        rows = list(csv.DictReader(stream))
    if args.data == "ghof":
        ghof(rows, args.plot)
    elif args.data == "davis":
        davis(rows)
    else:
        ca(rows)
