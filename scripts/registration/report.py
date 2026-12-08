"""Summarize paired effects, grouped uncertainty, and diagnostic oracle."""
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from summarize import auc, read_rows


def matrix(rows):
    by_method = defaultdict(dict)
    for r in rows:
        key = (r["scene"], int(r["frame"]))
        if key in by_method[r["method"]]:
            raise ValueError("Duplicate pair and method. Supply a fixed-threshold evaluation.")
        by_method[r["method"]][key] = float(r["corner_px"])
    keys = sorted(by_method["base"])
    if any(set(d) != set(keys) for d in by_method.values()):
        raise ValueError("Unpaired predictions")
    errors = {m: np.array([d[k] for k in keys]) for m, d in by_method.items()}
    errors["oracle"] = np.minimum.reduce(list(errors.values()))
    return keys, errors


def cluster_delta(base, other, names, samples=1500):
    clusters = [np.flatnonzero(names == s) for s in np.unique(names)]
    rng = np.random.default_rng(20261208)
    draws = rng.integers(len(clusters), size=(samples, len(clusters)))
    delta = []
    for draw in draws:
        idx = np.concatenate([clusters[i] for i in draw])
        delta.append(auc(other[idx], (1,))[0] - auc(base[idx], (1,))[0])
    return np.percentile(delta, [2.5, 97.5])


def main(files, output):
    fig, axes = plt.subplots(len(files), 2, squeeze=False, figsize=(8.4, len(files) * 2.8))
    colors = {"base": "#343434", "ecc": "#a06028", "patch": "#067984", "oracle": "#7367ae"}
    for row_num, file in enumerate(files):
        rows = read_rows(file)
        keys, errors = matrix(rows)
        scenes = np.array([k[0] for k in keys])
        label = rows[0]["matcher"]
        for kind in ["all", "i", "v"]:
            mask = np.array([kind == "all" or n[0] == kind for n in scenes])
            for m, e in errors.items():
                scores = auc(e[mask])
                delta = scores[0] - auc(errors["base"][mask])[0]
                ci = cluster_delta(errors["base"][mask], e[mask], scenes[mask]) if m != "base" else (0, 0)
                print(f"{label:10} {kind:4} {m:8} {scores.round(2)} Δ1 {delta:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]")
                if kind != "all":
                    ax = axes[row_num, int(kind == "v")]
                    x = np.linspace(0, 5, 200)
                    ax.plot(x, (e[mask, None] <= x).mean(axis=0)*100, label=m,
                            color=colors.get(m), ls="--" if m == "oracle" else "-")
                    ax.set_title(f"{label} · {'Illumination' if kind=='i' else 'Viewpoint'}")
                    ax.set(xlim=(0,5), ylim=(0,100), xlabel="Mean corner error (px)", ylabel="Recall (%)")
                    ax.grid(alpha=.2)
        axes[row_num,1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--plot", required=True)
    args = p.parse_args()
    main(args.files, args.plot)
