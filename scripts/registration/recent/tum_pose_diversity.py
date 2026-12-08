"""Quantify recoverable development error by choosing among two-view camera models."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tum import SPLITS


def main(args):
    keys = ["sequence", "gap", "source", "target"]
    d = (
        pd.read_csv("results/tum_dev_pairs.csv.gz")
        .pivot(index=keys, columns="method", values="epe")
        .reset_index()
    )
    pairs = {
        "pose": ["da3_large_1_1", "da3_sea_pnp"],
        "rgb": ["da3_large_1_1", "da3_sea_pnp", "sea_native_plane", "sea_native"],
    }
    rows = []
    for gap, g in d.groupby("gap"):
        for name, methods in pairs.items():
            b = g[methods].copy()
            oracle = b.min(axis=1)
            for seq in [*SPLITS["dev"], "macro"]:
                mask = (
                    (g.sequence == seq)
                    if seq != "macro"
                    else np.ones(len(g), dtype=bool)
                )
                bseq = b.loc[mask].groupby(g.loc[mask, "sequence"]).mean().mean()
                oscore = oracle[mask].groupby(g.loc[mask, "sequence"]).mean().mean()
                best = bseq.idxmin()
                rows.append(
                    dict(
                        gap=gap,
                        sequence=seq,
                        candidates=name,
                        pairs=mask.sum(),
                        best_fixed=best,
                        best_epe=bseq[best],
                        oracle=oscore,
                        change=oscore - bseq[best],
                    )
                )
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(pd.DataFrame(rows).query('sequence=="macro"').round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
