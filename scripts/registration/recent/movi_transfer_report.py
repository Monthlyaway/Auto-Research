"""Report zero-shot MOVi-to-TUM transfer on the fixed real-video pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def run(args):
    selected = json.loads((args.checkpoints / "checkpoints.json").read_text())[
        "selected"
    ]
    tables = []
    stats = []
    for split, n, seqs in [("test", 2313, 8), ("control", 345, 2)]:
        paths = sorted((args.root / ("movi-tum-" + split)).glob("*.csv"))
        if len(paths) != seqs or any("partial" in p.name for p in paths):
            raise ValueError(split)
        d = pd.concat([pd.read_csv(p) for p in paths])
        if set(d.method) != {
            "dense",
            "plane",
            "half_blend",
            "disagreement_cut",
            "disagreement_bins",
            "spatial-23",
            "spatial-47",
            "spatial-89",
            "scalar-23",
        }:
            raise ValueError("Unknown transfer readout")
        keys = ["sequence", "source", "target"]
        s = d.pivot(index=keys, columns="method", values="epe")
        if len(s) != n or not np.isfinite(s).all().all():
            raise ValueError("Incomplete transfer")
        original = pd.read_csv(
            f"results/tum_confirm_{split}/pair_predictions.csv.gz"
        ).query("gap==3")
        s = s.join(
            original.pivot(index=keys, columns="method", values="epe")[
                ["da3_sea_pnp", "sea_native_plane"]
            ],
            validate="one_to_one",
        )
        if not np.isfinite(s).all().all():
            raise ValueError("Unpaired external geometry")
        s = s.groupby(level="sequence").mean()
        rng = np.random.default_rng(2309)
        draw = rng.integers(len(s), size=(5000, len(s)))
        for name in ["scalar-23", "spatial-23", "spatial-47", "spatial-89"]:
            for base in [
                "dense",
                "plane",
                "scalar-23",
                "disagreement_cut",
                "disagreement_bins",
                "da3_sea_pnp",
            ]:
                if name == base:
                    continue
                v = (s[name] - s[base]).to_numpy()
                lo, hi = np.percentile(v[draw].mean(1), [2.5, 97.5])
                stats.append(
                    dict(
                        split=split,
                        model=name,
                        displayed=(name == selected),
                        comparator=base,
                        pairs=n,
                        sequences=seqs,
                        value=s[name].mean(),
                        base_value=s[base].mean(),
                        change=v.mean(),
                        lo=lo,
                        hi=hi,
                        wins=(v < 0).sum(),
                        ms=d[d.method == name].ms.median(),
                        replay_plane_delta=(s.plane - s.sea_native_plane).mean(),
                    )
                )
        tables.append(d.assign(split=split))
    args.output.mkdir(exist_ok=True, parents=True)
    pd.concat(tables, ignore_index=True).to_csv(
        args.output / "pairs_5090.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    result = pd.DataFrame(stats)
    result.to_csv(args.output / "summary.csv", index=False)
    print(result[result.displayed].round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs"))
    p.add_argument("--checkpoints", type=Path, default=Path("results/movi_blend"))
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
