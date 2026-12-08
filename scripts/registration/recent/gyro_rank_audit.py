"""Audit CamFlow confidence ranks on all frozen training and validation records."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def audit(cache, split):
    parts = json.loads(split.read_text())
    ids = {i: name for name in ("train", "validation") for i in parts[name]}
    if len(ids) != 9523:
        raise ValueError("Unexpected training partition")
    for p in sorted(cache.glob("*.npz")):
        i = int(p.stem)
        with np.load(p) as item:
            rank = item["ranks"]
        if not np.isfinite(rank).all():
            raise ValueError(p)
        yield dict(
            id=i,
            split=ids.get(i, "excluded"),
            tracks=len(rank),
            distinct_ranks=len(np.unique(rank)),
            rank_min=rank.min() if len(rank) else "",
            rank_max=rank.max() if len(rank) else "",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache", type=Path, default=Path("outputs/ghof-tracks-camflow-v1")
    )
    parser.add_argument(
        "--split", type=Path, default=Path("results/camflow_gyro_adapt/split.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = list(audit(args.cache, args.split))
    if [r["id"] for r in rows] != list(range(9568)):
        raise ValueError("Incomplete cache")
    with args.output.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for split in ("train", "validation", "excluded"):
        sub = [r for r in rows if r["split"] == split]
        print(
            split, sum(r["distinct_ranks"] == 1 for r in sub), "/", len(sub), flush=True
        )
