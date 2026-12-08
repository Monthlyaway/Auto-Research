"""Isolate row-dependent gyro information on the released GHOF-Cam field."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from confirmation import write_rows
from flow_baselines import metrics
from ghof_final_report import paired_summary
from track_data import sensor_flow


def rows(path):
    data = np.load(path, allow_pickle=True)
    if len(data) != 254:
        raise ValueError(len(data))
    for i, r in enumerate(data):
        h, w = r["mask"].shape
        y, x = np.mgrid[:h, :w]
        xy = np.column_stack((x.ravel(), y.ravel()))
        hi = r["homo"].reshape(-1, 3, 3)
        bands = sensor_flow(hi, xy, h).reshape(h, w, 2)
        sub = (slice(4, None, 8), slice(4, None, 8))
        grid = np.stack([x[sub], y[sub]], axis=-1).reshape(-1, 2).astype(np.float64)
        plane, _ = cv2.findHomography(grid, grid + bands[sub].reshape(-1, 2), method=0)
        if plane is None:
            raise ValueError(i)
        fields = [
            ("native_bands", bands),
            (
                "center_band",
                sensor_flow(hi[len(hi) // 2 : len(hi) // 2 + 1], xy, h).reshape(
                    h, w, 2
                ),
            ),
            (
                "single_fit_to_bands",
                (
                    cv2.perspectiveTransform(xy[None].astype(float), plane)[0] - xy
                ).reshape(h, w, 2),
            ),
        ]
        for label, f in fields:
            yield dict(
                sample=i,
                category=r["split"],
                method=label,
                bands=len(hi),
                departure_from_bands=np.linalg.norm(f - bands, axis=2).mean(),
                **metrics(f, r),
            )


def report(root):
    base = pd.read_csv("results/ghof_gyro_sensor.csv")
    d = pd.read_csv(root / "bands.csv")
    q = d.query('method=="native_bands"').sort_values("sample")
    if not np.allclose(q.epe, base.sort_values("sample").epe, atol=1e-5):
        raise ValueError("Mismatch with previous sensor reference")
    meta = pd.read_csv("results/ghof_scene_overlap.csv")[
        ["sample", "category", "component"]
    ]
    summaries = []
    for metric in ["epe", "pme", "valid_epe"]:
        t = (
            d.pivot(index=["sample", "category"], columns="method", values=metric)
            .reset_index()
            .merge(meta, validate="one_to_one")
        )
        if len(t) != 254 or t.isna().any().any():
            raise ValueError("Missing gyro estimates")
        for b in ["center_band", "single_fit_to_bands"]:
            summaries.append(
                dict(metric=metric, baseline=b, **paired_summary(t, b, "native_bands"))
            )
    table = pd.DataFrame(summaries)
    table.to_csv(root / "summary.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data", type=Path, default=Path("data/modern/camflow/GHOF-Cam.npy")
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    cv2.setNumThreads(1)
    a.output.mkdir(parents=True, exist_ok=True)
    if not (a.output / "bands.csv").exists():
        write_rows(a.output / "bands.csv", rows(a.data))
    report(a.output)
