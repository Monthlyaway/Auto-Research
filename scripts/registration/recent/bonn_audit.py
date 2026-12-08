"""Compare released mocap conventions with observed tracks on static Bonn recordings."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from bonn_geometry import depth, points, project, relative, rgb
from confirmation import write_rows
from bonn_geometry import records
from tum_timing import tracks


def audit(folder, smoke):
    offsets = [-40, -20, 0, 20, 40]
    t, colors, depths, _, _, valid_depth = records(folder)
    poses, valid = zip(*(records(folder, offset / 1000)[3:5] for offset in offsets))
    n = 0
    for i in range(0, len(t) - 3, 4):
        j = i + 3
        if not valid_depth[i] or not all(v[i] and v[j] for v in valid):
            continue
        images = [
            cv2.cvtColor(rgb(folder / colors[k]), cv2.COLOR_BGR2GRAY) for k in (i, j)
        ]
        tr = tracks(*images)
        if tr is None:
            continue
        p, obs = tr
        x, y = np.rint(p).astype(int).T
        z = depth(folder / depths[i])[y, x]
        keep = (z >= 0.4) & (z <= 6)
        if keep.sum() < 12:
            continue
        xyz = points(p[keep], z[keep])
        flow = np.linalg.norm(obs[keep] - p[keep], axis=1)
        for offset, pose in zip(offsets, poses):
            for conv in ["raw", "ros", "published"]:
                uv, _ = project(xyz, relative(pose, i, j, conv))
                err = np.linalg.norm(uv - obs[keep], axis=1)
                yield dict(
                    sequence=folder.name,
                    source=i,
                    target=j,
                    source_time=t[i],
                    target_time=t[j],
                    tracks=len(xyz),
                    convention=conv,
                    offset_ms=offset,
                    median=round(float(np.median(err)), 8),
                    mean=err.mean(),
                    motion_median=np.median(flow),
                )
        n += 1
        if smoke and n == 2:
            return
    if not n:
        raise ValueError(("No eligible static tracks", folder))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/bonn"))
    p.add_argument("--sequence", choices=["static_close_far", "static"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    write_rows(a.output, audit(a.data / ("rgbd_bonn_" + a.sequence), a.smoke))
