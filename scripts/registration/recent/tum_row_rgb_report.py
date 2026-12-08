"""Quantify camera EPE changes from estimated row exposure on complete recordings."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tum import SPLITS


def report(a):
    out = a.output
    d = pd.concat(
        pd.read_csv(a.root / ("tum-rgb-row-" + a.split) / (s + ".csv"))
        for s in SPLITS[a.split]
    )
    keys = ["sequence", "source", "target"]
    g = d.groupby(keys)
    count = {"test": 2313, "control": 345, "dev": 892}[a.split]
    revisions = ["none", "pair_cv", "inner", "central", "central_negative"]
    if (
        len(g) != count
        or len(d) != count * 10
        or set(d.method) != {"dense", "projective"}
        or set(d.correction) != set(revisions)
        or d.duplicated(keys + ["method", "correction"]).any()
        or g[["points", "visible_points", "source_time", "target_time"]]
        .nunique()
        .ne(1)
        .any()
        .any()
        or not np.isfinite(d[["epe", "correction_px", "correction_ms", "combined_ms"]])
        .all()
        .all()
        or not d.visible_epe.isna().eq(d.visible_points.eq(0)).all()
    ):
        raise ValueError("Incomplete RGB correction")
    support = g.first()
    original = (
        pd.read_csv(f"results/tum_relative_depth_{a.split}/pairs_4090d.csv.gz")
        .query('method=="sea_pred"')
        .set_index(keys)
        .sort_index()
    )
    dst = (
        "results/tum_dev_pairs.csv.gz"
        if a.split == "dev"
        else f"results/tum_confirm_{a.split}/pair_predictions.csv.gz"
    )
    da = (
        pd.read_csv(dst)
        .query('gap==3 and method in ["da3_sea_pnp","sea_native"]')
        .pivot(index=keys, columns="method", values="epe")
    )
    if not (support.index.equals(original.index) and support.index.equals(da.index)):
        raise ValueError("Different baseline pairs")
    for k in ["source_time", "target_time", "points", "visible_points"]:
        np.testing.assert_allclose(support[k], original[k], rtol=0, atol=1e-7)
    wide = d.pivot(index=keys, columns=["method", "correction"], values="epe")
    replay = pd.DataFrame(
        {
            "dense": wide[("dense", "none")] - da.sea_native,
            "projective": wide[("projective", "none")] - original.epe,
        }
    )
    audit = replay.abs().agg(["median", "mean", "max"]).T
    audit["macro_signed"] = replay.groupby(level="sequence").mean().mean()
    if audit.macro_signed.abs().max() > 0.02:
        raise ValueError(audit)
    seq = d.groupby(["sequence", "method", "correction"])[
        ["epe", "visible_epe", "correction_px"]
    ].mean()
    draw = np.random.default_rng(2309).integers(
        len(SPLITS[a.split]), size=(5000, len(SPLITS[a.split]))
    )
    contrasts = []
    for family, s in seq.groupby(level="method"):
        p = s.epe.droplevel("method").unstack("correction")
        p["da3_sea_pnp"] = da.da3_sea_pnp.groupby(level="sequence").mean()
        for base in p.columns.drop("central"):
            delta = (p.central - p[base]).to_numpy()
            lo, hi = np.quantile(delta[draw].mean(1), [0.025, 0.975])
            contrasts.append(
                dict(
                    split=a.split,
                    method=family,
                    comparator=base,
                    sequences=len(delta),
                    pairs=count,
                    central=p.central.mean(),
                    base=p[base].mean(),
                    change=delta.mean(),
                    lo=lo,
                    hi=hi,
                    wins=(delta < 0).sum(),
                )
            )
    out.mkdir(exist_ok=True, parents=True)
    d.to_csv(
        out / "pairs_5090.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    seq.to_csv(out / "sequences.csv")
    audit.to_csv(out / "replay.csv")
    t = pd.DataFrame(contrasts)
    t.to_csv(out / "summary.csv", index=False)
    timing = d.groupby(["method", "correction"])[
        ["pair_inputs_ms", "correction_ms", "combined_ms"]
    ].median()
    timing.to_csv(out / "timings_5090.csv")
    print(t.query('method=="projective"').round(5).to_string(index=False))
    fig, ax = plt.subplots(figsize=(7, 3.7), layout="constrained")
    p = seq.xs("projective", level="method").epe.unstack("correction")
    effects = p[["pair_cv", "inner", "central", "central_negative"]].subtract(
        p.none, axis=0
    )
    effects.plot.bar(ax=ax)
    ax.tick_params(axis="x", labelrotation=18)
    ax.legend(ncol=2, fontsize=8, frameon=False)
    ax.set(xlabel="", ylabel="Change in global-time camera EPE (px)")
    fig.savefig(out / "correction.png", dpi=165)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs"))
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--output", type=Path, required=True)
    report(p.parse_args())
