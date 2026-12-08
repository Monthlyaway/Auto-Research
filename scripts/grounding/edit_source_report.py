"""Compare source-classification and Qwen margins on identical held-out images."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def run(args):
    d = pd.read_csv(args.root / "heldout.csv.gz", dtype={"source_image": str})
    q = pd.read_csv(
        "results/finecops_global_5090.csv", dtype={"source_image": str}
    ).set_index("edit_id")
    comps = []
    for model in ["jpeg", "rgb"]:
        pivot = d.pivot(
            index=["edit_id", "source_image", "edit_type"],
            columns="original",
            values=model,
        ).reset_index()
        qa = q.loc[pivot.edit_id].reset_index()
        if not np.array_equal(pivot.source_image, qa.source_image):
            raise ValueError("Unmatched original IDs")
        scored = pd.DataFrame(
            dict(
                source_image=pivot.source_image,
                edit_type=pivot.edit_type,
                rank=(pivot[1] > pivot[0]).astype(float)
                + 0.5 * (pivot[1] == pivot[0])
                - qa["rank"],
                both=((pivot[1] >= 0) & (pivot[0] < 0)).astype(float) - qa.pair_correct,
            )
        )
        for typ in ["all", *sorted(scored.edit_type.unique())]:
            g = scored if typ == "all" else scored[scored.edit_type == typ]
            agg = g.groupby("source_image").agg(
                rank=("rank", "sum"), both=("both", "sum"), n=("rank", "size")
            )
            draws = np.random.default_rng(2309).integers(
                len(agg), size=(5000, len(agg))
            )
            for col in ["rank", "both"]:
                v = agg[col].to_numpy()
                lo, hi = np.percentile(
                    v[draws].sum(1) / agg.n.to_numpy()[draws].sum(1), [2.5, 97.5]
                )
                comps.append(
                    dict(
                        model=model,
                        edit_type=typ,
                        metric=col,
                        change=g[col].mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    pd.DataFrame(comps).to_csv(args.root / "vs_qwen.csv", index=False)
    s = pd.read_csv(args.root / "summary.csv")
    keys = ["all", "flip", "order", "object", "attribute", "swap_attr"]
    fig, ax = plt.subplots(figsize=(7.7, 3.4), layout="constrained")
    for model, dx, name in [
        ("jpeg", -0.17, "File headers"),
        ("rgb", 0, "Decoded pixels"),
        ("qwen", 0.17, "Qwen + expression"),
    ]:
        f = s[(s.model == model) & (s.metric == "rank")].set_index("type").loc[keys]
        ax.errorbar(
            np.arange(len(f)) + dx,
            100 * f["mean"],
            yerr=100 * np.stack((f["mean"] - f.lo, f.hi - f["mean"])),
            fmt="o",
            capsize=2,
            label=name,
        )
    ax.set(
        xticks=np.arange(len(keys)),
        xticklabels=keys,
        ylabel="Original ranked higher (%)",
        ylim=(-3, 104),
    )
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(args.root / "source_control.png", dpi=180)
    print(pd.DataFrame(comps).query('edit_type=="all"').round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args())
