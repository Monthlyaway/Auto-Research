"""Check mocap/RGB temporal alignment using bidirectional tracks in static development scenes."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from tum import K, depth_image, projection, records


def tracks(first, second):
    points = cv2.goodFeaturesToTrack(first, 600, 0.01, 9, blockSize=5)
    if points is None:
        return None
    opts = dict(
        winSize=(21, 21),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    q, ok, err = cv2.calcOpticalFlowPyrLK(first, second, points, None, **opts)
    back, ret, _ = cv2.calcOpticalFlowPyrLK(second, first, q, None, **opts)
    good = ok[:, 0].astype(bool) & ret[:, 0].astype(bool)
    good &= (np.linalg.norm(back[:, 0] - points[:, 0], axis=1) < 0.35) & (
        err[:, 0] < 15
    )
    return points[good, 0], q[good, 0]


def rows(folder, seq):
    stamps, rgbs, depths, _, _, valid_depth = records(folder)
    offsets = np.arange(-40, 41, 5)
    poses, valid = zip(*(records(folder, v / 1000)[3:5] for v in offsets))
    for i in range(0, len(stamps) - 3, 4):
        j = i + 3
        # Use exactly the same pairs and tracks at every offset.
        if not valid_depth[i] or not all(v[i] and v[j] for v in valid):
            continue
        a, b = [cv2.imread(str(folder / rgbs[k]), cv2.IMREAD_GRAYSCALE) for k in (i, j)]
        tr = tracks(a, b)
        if tr is None:
            continue
        p, q = tr
        x, y = np.rint(p).astype(int).T
        z = depth_image(folder / depths[i])[y, x]
        keep = (z >= 0.4) & (z <= 6)
        if keep.sum() < 12:
            continue
        rays = np.column_stack([p, np.ones(len(p))]) @ np.linalg.inv(K).T
        xyz = (rays * z[:, None])[keep]
        obs = q[keep]
        for offset, pose in zip(offsets, poses):
            transform = np.linalg.solve(pose[j], pose[i])
            uv = projection(xyz @ transform[:3, :3].T + transform[:3, 3])
            residual = np.linalg.norm(uv - obs, axis=1)
            yield dict(
                sequence=seq,
                source=i,
                target=j,
                offset_ms=offset,
                n=len(residual),
                median_px=np.median(residual),
                mean_px=residual.mean(),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/tum-fr3"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cv2.setNumThreads(1)
    with args.output.open("w") as f:
        writer = None
        for seq in ["structure_texture_near", "nostructure_texture_far"]:
            for row in rows(args.data / ("rgbd_dataset_freiburg3_" + seq), seq):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
