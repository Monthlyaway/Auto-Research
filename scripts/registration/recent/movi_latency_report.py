"""Audit the matched 5090 latency experiment and report absolute wall time."""

import argparse
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def report(src, dest):
    cfg = json.loads((src / "config.json").read_text())
    frames = pd.concat(
        pd.read_csv(f, dtype={"scene": str}) for f in sorted(src.glob("*.csv"))
    )
    keys = ["scene", "source", "target"]
    measurements = frames.pivot(index=keys, columns="method", values="ms")
    if (
        cfg["smoke"]
        or cfg["gpu"] != "NVIDIA GeForce RTX 5090"
        or measurements.shape != (3000, 3)
        or frames.scene.nunique() != 250
        or not np.isfinite(measurements).all().all()
        or not frames.groupby(keys).order.nunique().eq(3).all()
        or frames.camflow_max_diff.max() > 0.002
    ):
        raise ValueError("Incomplete paired timing")
    dest.mkdir(parents=True, exist_ok=True)
    data = frames.groupby("method")
    stats = data.agg(
        median_ms=("ms", "median"),
        mean_ms=("ms", "mean"),
        p90_ms=("ms", lambda x: x.quantile(0.9)),
        p95_ms=("ms", lambda x: x.quantile(0.95)),
        epe=("epe", "mean"),
        pairs=("ms", "count"),
    )
    stats.to_csv(dest / "summary.csv")
    sequence = (
        frames.groupby(["scene", "method"])
        .agg(median_ms=("ms", "median"), epe=("epe", "mean"))
        .reset_index()
    )
    sequence.to_csv(dest / "scenes.csv", index=False)
    fast = stats.loc["camflow_forward", "epe"]
    curve = pd.read_csv("results/movi_camflow_matched/epochs.csv")
    best = float(curve.val_epe.min())
    if abs(fast - best) > 0.001:
        raise ValueError(("Validation reference", fast, best))
    frames.to_csv(
        dest / "pairs_5090.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    shutil.copyfile(src / "config.json", dest / "config.json")
    fig, ax = plt.subplots(figsize=(6.2, 3.3), layout="constrained")
    for name, rows in data:
        x = np.sort(rows.ms)
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), label=name)
    ax.set(
        xlabel="Synchronized batch-one wall time (ms)",
        ylabel="Cumulative fraction of pairs",
        xlim=(0, frames.ms.quantile(0.99)),
    )
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(dest / "latency.png", dpi=160)
    print(stats.round(4).to_string(), "max discrepancy", frames.camflow_max_diff.max())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path("outputs/movi-latency-5090-v2"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report(a.source, a.output)
