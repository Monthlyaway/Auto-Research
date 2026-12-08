"""Plot the frozen CA comparison and its ablations on held-out videos."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ca_data import GROUPS
from ca_report import collect


def figure(table, output):
    keys, methods, errors = collect(table)
    groups = np.array([k[0] for k in keys])
    videos = np.array([k[1] for k in keys])
    base = errors[:, methods.index("native")]
    candidate = errors[:, methods.index("res_mask_lk")]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), constrained_layout=True)
    ax = axes[0]
    xy = np.arange(len(GROUPS))
    ax.bar(xy - .18, [base[groups == g].mean() for g in GROUPS], .36,
           color="#465467", label="Released HomoGAN")
    ax.bar(xy + .18, [candidate[groups == g].mean() for g in GROUPS], .36,
           color="#04796d", label="Residual + weighted tracks")
    ax.set_xticks(xy, GROUPS)
    ax.set_ylabel("Six-point error (px)")
    ax.set_title("Mean error by category")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    names = ["lk", "mask_lk", "residual", "res_lk", "res_mask_lk"]
    labels = ["Tracks", "Weighted tracks", "Residual pass", "Residual + tracks", "Residual + weighted tracks"]
    rng = np.random.default_rng(20261208)
    improvements = base[:, None] - errors[:, [methods.index(n) for n in names]]
    estimates, draws = [], []
    for g in GROUPS:
        sel = groups == g
        ids = np.unique(videos[sel])
        n = np.array([(videos == v).sum() for v in ids])
        sums = np.array([improvements[videos == v].sum(axis=0) for v in ids])
        take = rng.integers(len(ids), size=(2500, len(ids)))
        draws.append(sums[take].sum(axis=1) / n[take].sum(axis=1)[:, None])
        estimates.append(improvements[sel].mean(axis=0))
    center = np.mean(estimates, axis=0)
    lo, hi = np.quantile(np.mean(draws,axis=0), [.025,.975], axis=0)
    ax.errorbar(center, np.arange(len(names)), xerr=[center-lo,hi-center], fmt="o",
                color="#04796d", capsize=3)
    ax.axvline(0,color="#555555",lw=.8)
    ax.set_yticks(np.arange(len(names)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Error reduction from HomoGAN (px)")
    ax.set_title("Category-macro reduction and 95% interval")
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(Path(output),dpi=175)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("table")
    p.add_argument("output")
    args=p.parse_args()
    figure(args.table,args.output)
