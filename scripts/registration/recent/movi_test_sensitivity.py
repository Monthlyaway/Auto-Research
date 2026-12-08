"""Preserve the official score alongside its independently identified frame-disjoint subset."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def run(a):
    d = pd.read_csv(a.table, dtype={"scene": str})
    audit = json.loads(a.audit.read_text())
    excluded = {
        s
        for r in audit["shared_frames"].values()
        for split, s, _ in r["occurrences"]
        if split == "test"
    }
    if set(d.scene.unique()) & excluded != excluded or d.scene.nunique() != 999:
        raise ValueError("Incomplete test scenes")
    rows = []
    for partition, table in [
        ("official", d),
        ("frame_disjoint", d[~d.scene.isin(excluded)]),
    ]:
        for subset, z in table.groupby("subset"):
            counts = z.pivot(index="scene", columns="method", values="pairs")
            p = z.pivot(index="scene", columns="method", values="epe")
            if counts.isna().any().any() or counts.nunique(axis=1).ne(1).any():
                raise ValueError("Unpaired masks")
            p = p[counts.iloc[:, 0] > 0]
            if not np.isfinite(p).all().all():
                raise ValueError(subset)
            draws = np.random.default_rng(2309).integers(len(p), size=(5000, len(p)))
            for base in p:
                delta = (p["spatial-89"] - p[base]).to_numpy()
                lo, hi = np.percentile(delta[draws].mean(1), [2.5, 97.5])
                rows.append(
                    dict(
                        partition=partition,
                        subset=subset,
                        scenes=len(p),
                        comparator=base,
                        epe=p["spatial-89"].mean(),
                        base_epe=p[base].mean(),
                        change=delta.mean(),
                        lo=lo,
                        hi=hi,
                        wins=(delta < 0).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(a.output, index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--audit", type=Path, default=Path("results/movi_split_audit.json"))
    run(p.parse_args())
