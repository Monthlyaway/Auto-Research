"""Test exposure timing on an independent RGB-D camera using its static-scene tracks."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from bonn_geometry import (
    K,
    MAPS,
    MARKER_FROM_CAMERA,
    ROS,
    depth,
    points,
    project,
    relative,
    rgb,
)
from confirmation import write_rows
from bonn_geometry import records
from tum_row_time import DURATIONS, Trajectory
from tum_timing import tracks

HAND = ROS @ MARKER_FROM_CAMERA
INV = np.linalg.inv(HAND)


def sensor_rows(xy):
    mapped = cv2.remap(
        MAPS[1],
        xy[:, None].astype(np.float32),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return mapped.ravel()


def moving_projection(tr, xyz, t0, t1):
    r0, p0 = tr.pose(t0)
    r1, p1 = tr.pose(t1)
    marker = xyz @ HAND[:3, :3].T + HAND[:3, 3]
    world = r0.apply(marker) + p0
    target_marker = r1.inv().apply(world - p1)
    target = target_marker @ INV[:3, :3].T + INV[:3, 3]
    uv = target @ K.T
    return uv[:, :2] / uv[:, 2:].clip(min=1e-8)


def rows(folder, seq, smoke):
    ts, colors, depths, poses, _, depth_ok = records(folder)
    tr = Trajectory(np.loadtxt(folder / "groundtruth.txt"))
    count = 0
    for i in range(0, len(ts) - 3, 4):
        j = i + 3
        if not depth_ok[i]:
            continue
        images = [
            cv2.cvtColor(rgb(folder / colors[k]), cv2.COLOR_BGR2GRAY) for k in (i, j)
        ]
        track = tracks(*images)
        if track is None:
            continue
        p, q = track
        if len(p) < 12:
            continue
        a, b = sensor_rows(p), sensor_rows(q)
        in_image = (a >= 0) & (a <= 479) & (b >= 0) & (b <= 479)
        t0 = ts[i] + DURATIONS[:, None] / 1000 * ((a.astype(float) + 0.5) / 480 - 0.5)
        t1 = ts[j] + DURATIONS[:, None] / 1000 * ((b.astype(float) + 0.5) / 480 - 0.5)
        x, y = np.rint(p).astype(int).T
        z = depth(folder / depths[i])[y, x]
        keep = (
            in_image
            & (z >= 0.4)
            & (z <= 6)
            & tr.available(t0).all(0)
            & tr.available(t1).all(0)
        )
        if keep.sum() < 12:
            continue
        xyz = points(p[keep], z[keep])
        uv0, _ = project(xyz, relative(poses, i, j))
        obs = q[keep]
        outer = np.abs((a[keep] + 0.5) / 480 - 0.5) >= 0.25
        for ms, ta, tb in zip(DURATIONS, t0[:, keep], t1[:, keep]):
            uv = moving_projection(tr, xyz, ta, tb)
            if ms == 0:
                np.testing.assert_allclose(uv, uv0, atol=2e-8, rtol=1e-9)
            err = np.linalg.norm(uv - obs, axis=1)
            for zone, mask in [
                ("all", np.ones(len(xyz), bool)),
                ("middle_rows", ~outer),
                ("outer_rows", outer),
            ]:
                if mask.any():
                    yield dict(
                        sequence=seq,
                        source=i,
                        target=j,
                        source_time=ts[i],
                        target_time=ts[j],
                        zone=zone,
                        readout_ms=ms,
                        n=mask.sum(),
                        median_px=np.median(err[mask]),
                        mean_px=err[mask].mean(),
                    )
        count += 1
        if smoke and count == 2:
            return
    if not count:
        raise ValueError(folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sequence", required=True, choices=["static", "static_close_far"])
    p.add_argument("--data", type=Path, default=Path("data/bonn"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    a.output.mkdir(exist_ok=True, parents=True)
    path = a.output / (a.sequence + ".csv")
    if not path.exists():
        write_rows(
            path, rows(a.data / ("rgbd_bonn_" + a.sequence), a.sequence, a.smoke)
        )
