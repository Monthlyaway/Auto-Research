"""Summarize target movement and joint support for the TUM shutter diagnostic."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tum import SPLITS


def run(dest):
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    recordings = []
    for split, seqs in SPLITS.items():
        root = Path("outputs") / ("tum-row-target-" + split)
        raw = pd.concat(pd.read_csv(root / (s + ".csv")) for s in seqs)
        d = raw.query('zone=="all"')
        keys = ["sequence", "source", "target"]
        old = (
            pd.read_csv(f"results/tum_relative_depth_{split}/pairs_4090d.csv.gz")
            .query('method=="sea_pred"')
            .set_index(keys)
            .sort_index()
        )
        replay = d.set_index(keys).sort_index()
        if (
            not old.index.equals(replay.index)
            or raw.duplicated(keys + ["zone"]).any()
            or len(raw) != 3 * len(d)
        ):
            raise ValueError(split)
        np.testing.assert_array_equal(old.points, replay.global_points)
        np.testing.assert_allclose(
            old[["source_time", "target_time"]],
            replay[["source_time", "target_time"]],
            atol=1e-8,
            rtol=0,
        )
        for col in ["global_points", "common_points", "unconverged"]:
            grid = raw.pivot(index=keys, columns="zone", values=col)
            np.testing.assert_array_equal(
                grid["all"], grid.outer_rows + grid.middle_rows
            )
        rows.append(raw.assign(split=split))
        by = (
            raw.groupby(["sequence", "zone"])
            .agg(
                target_shift_px=("target_shift_px", "mean"),
                motion_px=("global_motion_px", "mean"),
                pairs=("source", "count"),
                points=("global_points", "sum"),
                common=("common_points", "sum"),
                unconverged=("unconverged", "sum"),
            )
            .reset_index()
        )
        recordings.append(by.assign(split=split))
    allseq = pd.concat(recordings)
    stats = allseq.groupby(["split", "zone"]).agg(
        shift_px=("target_shift_px", "mean"),
        motion_px=("motion_px", "mean"),
        pairs=("pairs", "sum"),
        points=("points", "sum"),
        common=("common", "sum"),
        unconverged=("unconverged", "sum"),
    )
    stats["retained"] = stats.common / stats.points
    stats.to_csv(dest / "summary.csv")
    allseq.to_csv(dest / "sequences.csv", index=False)
    pd.concat(rows).to_csv(
        dest / "pairs.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    fig, ax = plt.subplots(figsize=(6.6, 4.3), layout="constrained")
    table = allseq.query('split=="test"').pivot(
        index="sequence", columns="zone", values="target_shift_px"
    )
    table[["middle_rows", "outer_rows"]].plot.barh(ax=ax)
    ax.set(xlabel="Displacement between two target definitions (px)", ylabel="")
    ax.legend(["Middle rows", "Outer rows"], frameon=False)
    fig.savefig(dest / "target_shift.png", dpi=160)
    print(stats.round(4).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args().output)
