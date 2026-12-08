"""Check scene-selected readouts on paired real recordings without using TUM for selection."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tum import SPLITS


def run(a):
    names = {
        "plane_mean": ["plane_mean_triangle-89", "triangle-89", "spatial-89"],
        "variants": ["flow_spatial-47", "centered-89", "triangle-89", "spatial-89"],
    }[a.family]
    saved = pd.read_csv("results/movi_ablations/checkpoints.csv")
    if not set(names) <= set(saved[saved.selected].method):
        raise ValueError("Nonselected run")
    rows = []
    tables = []
    for split in ["test", "control"]:
        folder = (
            Path("outputs/movi-plane-mean") / ("tum-" + split)
            if a.family == "plane_mean"
            else Path("outputs") / ("movi-variants-tum-" + split)
        )
        d = pd.concat(pd.read_csv(folder / (name + ".csv")) for name in SPLITS[split])
        keys = ["sequence", "source", "target"]
        meta = ["source_time", "target_time", "points", "visible_points"]
        ref = pd.read_csv(f"results/tum_confirm_{split}/pair_predictions.csv.gz").query(
            "gap==3"
        )
        anchor = d.query('method=="spatial-89"').set_index(keys).sort_index()
        archive = (
            pd.read_csv("results/movi_tum/pairs_5090.csv.gz")
            .query('split==@split and method=="spatial-89"')
            .set_index(keys)
            .sort_index()
        )
        if not anchor.index.equals(archive.index) or not np.allclose(
            anchor[meta], archive[meta], atol=1e-8, rtol=0
        ):
            raise ValueError("Mismatched transfer pairs")
        np.testing.assert_allclose(anchor.epe, archive.epe, rtol=1e-5, atol=1e-5)
        origin = ref.pivot(index=keys, columns="method", values="epe")
        p = d.pivot(index=keys, columns="method", values="epe")
        if (
            not p.index.equals(origin.index)
            or not np.isfinite(p).all().all()
            or d.groupby(keys)[meta].nunique().ne(1).any().any()
        ):
            raise ValueError(split)
        p = p.join(origin[["da3_sea_pnp", "camflow"]])
        table = p.groupby(level="sequence").mean()
        draw = np.random.default_rng(2309).integers(len(table), size=(5000, len(table)))
        for m in names:
            for cmp in ["spatial-89", "triangle-89", "plane", "da3_sea_pnp", "camflow"]:
                change = (table[m] - table[cmp]).to_numpy()
                lo, hi = np.quantile(change[draw].mean(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        method=m,
                        comparator=cmp,
                        sequences=len(table),
                        pairs=len(p),
                        epe=table[m].mean(),
                        base=table[cmp].mean(),
                        change=change.mean(),
                        lo=lo,
                        hi=hi,
                        wins=(change < 0).sum(),
                        median_ms=d[d.method == m].ms.median(),
                    )
                )
        tables.append(d.assign(split=split))
        if split == "test":
            fig, ax = plt.subplots(figsize=(7.3, 4.5), layout="constrained")
            delta = table[names].subtract(table.da3_sea_pnp, axis=0)
            for m in names:
                ax.plot(delta[m], np.arange(len(table)), "o", label=m, alpha=0.8)
            ax.set(
                yticks=np.arange(len(table)),
                yticklabels=table.index,
                xlabel="Three-frame EPE minus DA3/SEA (px)",
            )
            ax.axvline(0, color=".55", linewidth=0.8)
            ax.legend(frameon=False, fontsize=8)
            fig.savefig(a.output / "transfer.png", dpi=160)
    pd.concat(tables).to_csv(
        a.output / "pairs_5090.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    t = pd.DataFrame(rows)
    t.to_csv(a.output / "summary.csv", index=False)
    print(t.query('comparator=="da3_sea_pnp"').round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--family", choices=["plane_mean", "variants"], required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    run(a)
