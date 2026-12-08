"""Pair the gyro-adapted CamFlow with released checkpoints on the CA-Homo split."""

import argparse
from pathlib import Path

import pandas as pd

from ghof_final_report import paired_summary


def report(args):
    parts = sorted(p for p in args.shards.glob("*.csv") if "partial" not in p.name)
    if len(parts) != 33:
        raise ValueError("Incomplete CA-Homo videos")
    tables = []
    for name, files in [
        ("finetuned", parts),
        ("frozen", [Path("results/ca_camflow_tracks_4090d.csv")]),
        ("sea", [Path("results/ca_sea_4090d.csv")]),
    ]:
        df = pd.concat(
            [pd.read_csv(p, dtype={"video": str}) for p in files], ignore_index=True
        )
        if name == "finetuned":
            df.to_csv(
                args.output / "ca_4090d.csv.gz",
                index=False,
                compression={"method": "gzip", "mtime": 0},
            )
        required = {"dense", "plane"} if name == "sea" else {"released", "tracks"}
        if set(df.method) != required:
            raise ValueError((name, set(df.method)))
        df["method"] = name + "_" + df.method
        tables.append(df)
    combined = pd.concat(tables, ignore_index=True)
    keys = ["group", "video", "split", "pair"]
    comparisons = []
    for metric in ["min_direction_px", "error_px"]:
        d = combined.pivot(index=keys, columns="method", values=metric).reset_index()
        if len(d) != 4200 or d.isna().any().any():
            raise ValueError("Unpaired predictions")
        d = d.rename(columns={"group": "category", "video": "component"})
        for label, group in [("all", d), ("test", d[d.split == "test"])]:
            if (len(group), group.component.nunique()) != {
                "all": (4200, 33),
                "test": (2586, 23),
            }[label]:
                raise ValueError(label)
            for m, b in [
                ("finetuned_released", "frozen_released"),
                ("finetuned_tracks", "frozen_tracks"),
                ("finetuned_tracks", "finetuned_released"),
                ("finetuned_released", "sea_dense"),
                ("finetuned_tracks", "sea_dense"),
            ]:
                comparisons.append(
                    dict(
                        split=label,
                        metric=metric,
                        method=m,
                        comparator=b,
                        **paired_summary(group, b, m),
                    )
                )
    result = pd.DataFrame(comparisons)
    result.to_csv(args.output / "ca_summary.csv", index=False)
    print(
        result.query('split=="test" and metric=="min_direction_px"')
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shards", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    report(p.parse_args())
