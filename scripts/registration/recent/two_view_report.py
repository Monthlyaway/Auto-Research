"""Score fixed RGB geometry on the published GHOF-Cam and CA-Homo metrics."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ghof_final_report import paired_summary


def ghof(root):
    d = pd.read_csv(root / "ghof.csv")
    generic = pd.read_csv("results/ghof_generic_4090d.csv")
    generic = generic[generic.method.isin(["sea_native", "sea_native_plane"])]
    cam = pd.read_csv("results/ghof_camflow_5090.csv")
    tune = pd.read_csv("results/camflow_gyro_adapt/ghof_4090d.csv")
    tune["method"] = "tuned_" + tune.method
    rows = pd.concat([d, generic, cam, tune], ignore_index=True)
    groups = pd.read_csv("results/ghof_scene_overlap.csv")[
        ["sample", "category", "component"]
    ]
    keys = ["sample", "category"]
    for metric in ["epe", "valid_epe", "pme"]:
        q = rows.pivot(index=keys, columns="method", values=metric).reset_index()
        q = q.merge(groups, on=keys, validate="one_to_one")
        if len(q) != 254 or q.isna().any().any():
            raise ValueError("Unmatched GHOF pairs")
        yield (
            "all",
            metric,
            q,
            [
                "sea_native",
                "sea_native_plane",
                "released",
                "tracks",
                "tuned_released",
                "tuned_tracks",
            ],
        )


def ca(root):
    paths = sorted(root.glob("*.csv"))
    if len(paths) != 33 or any("partial" in p.name for p in paths):
        raise ValueError("Incomplete CA videos")
    frames = [pd.concat([pd.read_csv(p, dtype={"video": str}) for p in paths])]
    for method in ["sea", "dmhomo", "camflow", "realsh"]:
        df = pd.read_csv(f"results/ca_{method}_4090d.csv", dtype={"video": str})
        if method == "sea":
            df["method"] = "sea_" + df.method
        frames.append(df)
    rows = pd.concat(frames, ignore_index=True)
    for metric in ["min_direction_px", "error_px"]:
        q = rows.pivot(
            index=["group", "video", "split", "pair"], columns="method", values=metric
        ).reset_index()
        if len(q) != 4200 or q.isna().any().any():
            raise ValueError("Unmatched CA predictions")
        for label, frame in [("all", q), ("test", q[q.split == "test"])]:
            if label == "test" and (len(frame) != 2586 or frame.video.nunique() != 23):
                raise ValueError("Incorrect CA held-out split")
            yield (
                label,
                metric,
                frame.rename(columns={"group": "category", "video": "component"}),
                ["sea_dense", "sea_plane", "dmhomo", "camflow", "realsh"],
            )


def run(args):
    results = []
    for split, metric, frame, bases in (ghof if args.dataset == "ghof" else ca)(
        args.root
    ):
        for method in ["da3_large_1_1", "da3_sea_pnp"]:
            for base in [*bases, "da3_large_1_1"]:
                if base == method:
                    continue
                results.append(
                    dict(
                        split=split,
                        metric=metric,
                        method=method,
                        comparator=base,
                        **paired_summary(frame, base, method),
                    )
                )
    df = pd.DataFrame(results)
    args.output.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output / "comparisons.csv", index=False)
    raw = pd.concat(
        [pd.read_csv(p, dtype={"video": str}) for p in sorted(args.root.glob("*.csv"))]
    )
    if not np.isfinite(raw.ms).all():
        raise ValueError("Invalid timing")
    raw.to_csv(
        args.output / "pairs_4090d.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    print(
        df.query(
            'method=="da3_sea_pnp" and (metric=="epe" or (metric=="min_direction_px" and split=="test"))'
        )
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["ghof", "ca"])
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    run(p.parse_args())
