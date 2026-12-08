"""Check geometry replay and summarize calibration and source-depth perturbations."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tum import SPLITS


def report(root, output):
    d = pd.concat(pd.read_csv(root / (s + ".csv")) for s in SPLITS["dev"])
    keys = ["sequence", "source", "target"]
    s = d.pivot(index=keys, columns="method", values="epe").sort_index()
    meta = ["source_time", "target_time", "points"]
    if (
        len(s) != 892
        or not np.isfinite(s).all().all()
        or d.groupby(keys)[meta].nunique().ne(1).any().any()
    ):
        raise ValueError("Incomplete paired predictions")
    replay = (
        pd.read_csv("results/tum_dev_pairs.csv.gz")
        .query('gap==3 and method=="da3_sea_pnp"')
        .set_index(keys)
        .sort_index()
    )
    if not replay.index.equals(s.index) or not np.allclose(
        replay.epe, s.pred_original, rtol=1e-4, atol=1e-5
    ):
        raise ValueError("Failed to reproduce original solver")
    seq = s.groupby(level="sequence").mean()
    rng = np.random.default_rng(2309)
    draw = rng.integers(len(seq), size=(5000, len(seq)))
    rows = []
    for base in ["pred_original", "pred_fixed_K"]:
        for method in seq:
            delta = (seq[method] - seq[base]).to_numpy()
            lo, hi = np.percentile(delta[draw].mean(1), [2.5, 97.5])
            rows.append(
                dict(
                    method=method,
                    comparator=base,
                    sequences=len(seq),
                    pairs=len(s),
                    epe=seq[method].mean(),
                    change=delta.mean(),
                    lo=lo,
                    hi=hi,
                    wins=(delta < 0).sum(),
                )
            )
    output.mkdir(exist_ok=True, parents=True)
    t = pd.DataFrame(rows)
    t.to_csv(output / "comparisons.csv", index=False)
    seq.to_csv(output / "sequences.csv")
    d.to_csv(
        output / "pairs_5090.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    print(t[t.comparator == "pred_original"].round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    report(a.root, a.output)
