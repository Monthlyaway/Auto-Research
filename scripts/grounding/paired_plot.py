"""Plot FineCops paired visual rankings and fixed-threshold decisions."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("summary", type=Path)
p.add_argument("figure", type=Path)
a = p.parse_args()
d = pd.read_csv(a.summary)
order = ["all", "flip", "order", "object", "attribute", "swap_attr"]
fig, ax = plt.subplots(figsize=(8.4, 3.4), layout="constrained")
for metric, label, dy, color in [
    ("rank", "Original ranked higher", -0.15, "#167570"),
    ("pair_correct", "Both decisions correct", 0.15, "#ad5830"),
]:
    x = d[d.metric == metric].set_index("edit_type").loc[order]
    ax.errorbar(
        np.arange(len(x)) + dy,
        100 * x["mean"],
        yerr=100 * np.stack((x["mean"] - x.lo, x.hi - x["mean"])),
        color=color,
        label=label,
        fmt="o",
        capsize=3,
    )
ax.set(
    xticks=np.arange(len(order)),
    xticklabels=order,
    ylabel="Percent of pairs",
    ylim=(0, 100),
)
ax.grid(axis="y", alpha=0.2)
ax.legend(frameon=False, loc="lower right")
fig.savefig(a.figure, dpi=180)
