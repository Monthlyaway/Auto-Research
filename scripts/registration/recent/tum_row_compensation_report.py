"""Compare motion-capture row compensation on identical development observations."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tum import SPLITS


def report(root, out):
    pairs = pd.concat(pd.read_csv(root / (s + ".csv")) for s in SPLITS["dev"])
    keys = ["sequence", "source", "target"]
    labels = (
        pd.read_csv("results/tum_row_targets/pairs.csv.gz")
        .query('split=="dev" and zone=="all"')
        .set_index(keys)
        .sort_index()
    )
    corrections = ["none", "oracle", "rotation", "negative", "permuted"]
    grouped = pairs.groupby(keys)
    if (
        len(grouped) != 892
        or grouped.size().ne(10).any()
        or pairs.duplicated(keys + ["method", "correction"]).any()
        or set(pairs.correction) != set(corrections)
        or set(pairs.method) != {"dense", "projective"}
        or grouped[["global_points", "common_points", "source_time", "target_time"]]
        .nunique()
        .ne(1)
        .any()
        .any()
        or not grouped.first().index.equals(labels.index)
        or not pairs.device.eq("cuda").all()
    ):
        raise ValueError("Incomplete or different development pairs")
    first = grouped.first()
    cols = ["global_points", "common_points", "source_time", "target_time"]
    np.testing.assert_allclose(first[cols], labels[cols], rtol=0, atol=1e-7)
    wide = pairs.pivot(index=keys, columns=["method", "correction"])
    base = (
        pd.read_csv("results/tum_row_rescore_dev/pairs_5090.csv.gz")
        .query('method=="dense"')
        .set_index(keys)
        .sort_index()
    )
    for metric in ["global_epe", "row_epe"]:
        np.testing.assert_allclose(
            wide[(metric, "dense", "none")], base[metric], atol=1e-5, rtol=1e-6
        )
    for method in ["dense", "projective"]:
        np.testing.assert_allclose(
            wide[("global_epe", method, "oracle")],
            wide[("row_epe", method, "oracle")],
            atol=1e-10,
        )
        np.testing.assert_allclose(
            wide[("delta_residual", method, "none")], labels.target_shift_px, atol=1e-10
        )
    for correction in corrections:
        np.testing.assert_allclose(
            wide[("row_epe", "dense", correction)],
            wide[("row_epe", "dense", "none")],
            atol=1e-10,
        )
    out.mkdir(exist_ok=True, parents=True)
    pairs.to_csv(
        out / "pairs_5090.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    seq = pairs.groupby(["sequence", "method", "correction"])[
        ["global_epe", "row_epe", "delta_residual"]
    ].mean()
    seq.to_csv(out / "sequences.csv")
    stats = []
    for method in ["dense", "projective"]:
        s = seq.xs(method, level="method")
        for correction in corrections:
            for target in ["global_epe", "row_epe"]:
                model = s.xs(correction, level="correction")[target]
                base = s.xs("none", level="correction")[target]
                delta = (model - base).to_numpy()
                draw = np.random.default_rng(2309).choice(delta, (5000, len(delta)))
                lo, hi = np.quantile(draw.mean(1), [0.025, 0.975])
                stats.append(
                    dict(
                        method=method,
                        correction=correction,
                        target=target,
                        value=model.mean(),
                        base=base.mean(),
                        change=delta.mean(),
                        lo=lo,
                        hi=hi,
                        wins=(delta < 0).sum(),
                    )
                )
    pd.DataFrame(stats).to_csv(out / "summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.2, 3.7), layout="constrained")
    p = seq.xs("projective", level="method").global_epe.unstack()
    p[corrections].subtract(p.none, axis=0).plot(kind="bar", ax=ax)
    ax.set(ylabel="Change in global-time camera EPE (px)", xlabel="")
    ax.tick_params(axis="x", labelrotation=12)
    ax.legend(ncol=3, fontsize=8, frameon=False)
    fig.savefig(out / "compensation.png", dpi=160)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--root", type=Path, default=Path("outputs/tum-row-compensation-dev")
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report(a.root, a.output)
