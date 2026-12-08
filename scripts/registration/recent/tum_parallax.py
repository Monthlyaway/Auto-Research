"""Stratify frozen TUM predictions by target-field departure from a single plane."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def analyze(args):
    source = {
        "dev": "results/tum_dev_pairs.csv.gz",
        "test": "results/tum_confirm_test/pair_predictions.csv.gz",
        "control": "results/tum_confirm_control/pair_predictions.csv.gz",
    }
    methods = [
        "da3_sea_pnp",
        "sea_native_plane",
        "label_plane",
        "da3_large_1_1",
        "zero",
    ]
    data = {}
    keys = ["sequence", "gap", "source", "target"]
    for split, path in source.items():
        d = pd.read_csv(path)
        d = d[d.method.isin(methods)]
        v = d.pivot(index=keys, columns="method", values="epe").reset_index()
        if set(methods) - set(v) or not np.isfinite(v[methods]).all().all():
            raise ValueError(path)
        data[split] = v
    # Assign bins by label-only quantiles on development; these are explanatory strata.
    cut = np.quantile(data["dev"].query("gap == 3").label_plane, [1 / 3, 2 / 3])
    cuts = [-np.inf, *cut, np.inf]
    details = []
    for split, v in data.items():
        v = v.copy()
        v["stratum"] = pd.cut(
            v.label_plane, cuts, labels=["low", "middle", "high"], include_lowest=True
        )
        for (gap, seq, bin_), s in v.groupby(
            ["gap", "sequence", "stratum"], observed=True
        ):
            details.append(
                dict(
                    split=split,
                    gap=gap,
                    sequence=seq,
                    stratum=bin_,
                    pairs=len(s),
                    target_plane=s.label_plane.mean(),
                    motion=s.zero.mean(),
                    gain_plane=(s.sea_native_plane - s.da3_sea_pnp).mean(),
                    gain_direct=(s.da3_large_1_1 - s.da3_sea_pnp).mean(),
                )
            )
    rows = pd.DataFrame(details)
    args.output.mkdir(exist_ok=True, parents=True)
    rows.to_csv(args.output / "strata.csv", index=False)
    pd.Series(cut, name="development_cut_px").to_csv(
        args.output / "cutoffs.csv", index=False
    )
    summary = []
    for (split, gap, bin_), sub in rows.groupby(["split", "gap", "stratum"]):
        rng = np.random.default_rng(2309)
        idx = rng.integers(len(sub), size=(5000, len(sub)))
        for cmp in ["plane", "direct"]:
            gain = sub["gain_" + cmp].to_numpy()
            lo, hi = np.percentile(gain[idx].mean(1), [2.5, 97.5])
            summary.append(
                dict(
                    split=split,
                    gap=gap,
                    stratum=bin_,
                    comparator=cmp,
                    pairs=sub.pairs.sum(),
                    sequences=len(sub),
                    motion=sub.motion.mean(),
                    target_plane=sub.target_plane.mean(),
                    gain=gain.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    t = pd.DataFrame(summary)
    t.to_csv(args.output / "summary.csv", index=False)
    t = t.query('split=="test" and comparator=="plane"')
    fig, ax = plt.subplots(figsize=(6.5, 3.4), layout="constrained")
    for i, gap in enumerate([1, 3, 10]):
        s = t[t.gap == gap].set_index("stratum").reindex(["low", "middle", "high"])
        ax.errorbar(
            np.arange(3) + (i - 1) * 0.14,
            s.gain,
            yerr=np.stack([s.gain - s.lo, s.hi - s.gain]),
            fmt="o",
            capsize=2,
            label=f"gap {gap}",
        )
    ax.axhline(0, color=".5", lw=0.7)
    ax.set(
        xticks=np.arange(3),
        xticklabels=[
            f"≤ {cut[0]:.2f} px",
            f"{cut[0]:.2f}–{cut[1]:.2f} px",
            f"> {cut[1]:.2f} px",
        ],
        xlabel="EPE of plane fitted to target camera field",
        ylabel="SEA plane minus depth-fit EPE (px)",
    )
    ax.legend(frameon=False)
    fig.savefig(args.output / "strata.png", dpi=180)
    plt.close(fig)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    analyze(p.parse_args())
