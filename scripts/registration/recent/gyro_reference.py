"""Measure discrepancy between the physical gyro teacher and the external GHOF targets."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from confirmation import write_rows
from flow_baselines import metrics
from track_data import sensor_flow


def rows(archive):
    items = np.load(archive, allow_pickle=True)
    if len(items) != 254:
        raise ValueError(len(items))
    for i, r in enumerate(items):
        height, width = r["mask"].shape
        y, x = np.mgrid[:height, :width]
        xy = np.column_stack((x.ravel(), y.ravel()))
        h = r["homo"].reshape(-1, 3, 3)
        field = sensor_flow(h, xy, height).reshape(height, width, 2)
        yield dict(
            sample=i, category=r["split"], method="sensor_gyro", **metrics(field, r)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", default="data/modern/camflow/GHOF-Cam.npy")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cv2.setNumThreads(1)
    write_rows(args.output, rows(args.archive))
