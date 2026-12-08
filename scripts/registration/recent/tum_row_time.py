"""Check row-dependent pose timestamps against tracks in the two static TUM scenes."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from confirmation import write_rows
from tum import K, depth_image, projection, records
from tum_timing import tracks

SEQUENCES = ["structure_texture_near", "nostructure_texture_far"]
DURATIONS = np.array([0, 8, -8, 16, -16, 24, -24, 32, -32])


class Trajectory:
    def __init__(self, data):
        self.ts, idx = np.unique(data[:, 0], return_index=True)
        data = data[idx]
        self.trans = data[:, 1:4]
        self.rot = Slerp(self.ts, Rotation.from_quat(data[:, 4:]))

    def available(self, query):
        ix = np.searchsorted(self.ts, query, side="right").clip(1, len(self.ts) - 1)
        return (
            (query >= self.ts[0])
            & (query <= self.ts[-1])
            & (self.ts[ix] - self.ts[ix - 1] <= 0.04)
        )

    def pose(self, query):
        return self.rot(query), np.column_stack(
            [np.interp(query, self.ts, self.trans[:, k]) for k in range(3)]
        )


def rows(folder, seq, smoke):
    times, rgbs, depths, poses, _, valid_depth = records(folder)
    traj = Trajectory(np.loadtxt(folder / "groundtruth.txt"))
    count = 0
    for i in range(0, len(times) - 3, 4):
        j = i + 3
        if not valid_depth[i]:
            continue
        imgs = [cv2.imread(str(folder / rgbs[k]), cv2.IMREAD_GRAYSCALE) for k in (i, j)]
        tr = tracks(*imgs)
        if tr is None:
            continue
        p, q = tr
        x, y = np.rint(p).astype(int).T
        z = depth_image(folder / depths[i])[y, x]
        # Mid-row is anchored at the published frame time. The observed target
        # track row is available for this camera calibration diagnostic.
        src = times[i] + DURATIONS[:, None] / 1000 * (
            (p[:, 1].astype(float) + 0.5) / 480 - 0.5
        )
        dst = times[j] + DURATIONS[:, None] / 1000 * (
            (q[:, 1].astype(float) + 0.5) / 480 - 0.5
        )
        keep = (
            (z >= 0.4)
            & (z <= 6)
            & traj.available(src).all(0)
            & traj.available(dst).all(0)
        )
        if keep.sum() < 12:
            continue
        p, q, z = p[keep], q[keep], z[keep]
        rays = np.column_stack((p, np.ones(len(p)))) @ np.linalg.inv(K).T
        xyz = rays * z[:, None]
        g = np.linalg.solve(poses[j], poses[i])
        global_uv = projection(xyz @ g[:3, :3].T + g[:3, 3])
        for ms, ta, tb in zip(DURATIONS, src[:, keep], dst[:, keep]):
            a, t0 = traj.pose(ta)
            b, t1 = traj.pose(tb)
            uv = projection(b.inv().apply(a.apply(xyz) + t0 - t1))
            if ms == 0:
                np.testing.assert_allclose(uv, global_uv, atol=1e-8, rtol=1e-9)
            err = np.linalg.norm(uv - q, axis=1)
            for zone, mask in [
                ("all", np.ones(len(q), bool)),
                ("outer_rows", np.abs((p[:, 1] + 0.5) / 480 - 0.5) >= 0.25),
                ("middle_rows", np.abs((p[:, 1] + 0.5) / 480 - 0.5) < 0.25),
            ]:
                if mask.any():
                    yield dict(
                        sequence=seq,
                        source=i,
                        target=j,
                        readout_ms=ms,
                        zone=zone,
                        n=mask.sum(),
                        median_px=np.median(err[mask]),
                        mean_px=err[mask].mean(),
                    )
        count += 1
        if smoke and count == 2:
            return
    if count == 0:
        raise ValueError(seq)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/tum-fr3"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    for seq in SEQUENCES:
        dest = a.output / (seq + ".csv")
        if not dest.exists():
            write_rows(
                dest, rows(a.data / ("rgbd_dataset_freiburg3_" + seq), seq, a.smoke)
            )
        print(seq, flush=True)
