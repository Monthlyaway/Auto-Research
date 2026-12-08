"""Measure sensitivity of TUM geometry to a frozen RGB row readout at common support."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from tum import PIXELS, SPLITS, evaluation_pairs, projection
from tum_row_time import Trajectory
from confirmation import write_rows


def to_pose(tr, times):
    rot, t = tr.pose(np.clip(times, tr.ts[0], tr.ts[-1]))
    return rot, t, tr.available(times)


def shift_time(t, y):
    return t + 0.024 * ((y + 0.5) / 480 - 0.5)


def row_fields(tr, xyz, global_flow, t0, t1):
    # For the source, every point along a given row shares its acquisition time.
    y, index = np.unique(PIXELS[:, 1], return_inverse=True)
    rot, pos, ok = to_pose(tr, shift_time(t0, y))
    world = Rotation.from_quat(rot.as_quat()[index]).apply(xyz) + pos[index]
    uv = PIXELS + global_flow
    supported = ok[index].copy()
    # Each target row depends on the target projection, solved by fixed-point iteration.
    for _ in range(6):
        rot, pos, valid = to_pose(tr, shift_time(t1, uv[:, 1].clip(0, 479)))
        camera = rot.inv().apply(world - pos)
        update = projection(camera)
        diff = np.linalg.norm(update - uv, axis=1)
        supported &= valid
        uv = update
    converged = diff <= 1e-3
    inside = (
        (camera[:, 2] > 0)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < 640)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < 480)
    )
    return uv - PIXELS, supported & inside, converged


def rows(folder, seq, smoke):
    tr = Trajectory(np.loadtxt(folder / "groundtruth.txt"))
    for _, i, j, t0, t1, _, xyz, truth, valid, _ in evaluation_pairs(folder, gaps=(3,)):
        field, sup, conv = row_fields(tr, xyz, truth, t0, t1)
        stable = valid & sup & conv
        if not stable.any():
            raise ValueError((seq, i))
        err = np.linalg.norm(field - truth, axis=1)
        for name, region in [
            ("all", np.ones(len(err), bool)),
            ("outer_rows", np.abs((PIXELS[:, 1] + 0.5) / 480 - 0.5) >= 0.25),
            ("middle_rows", np.abs((PIXELS[:, 1] + 0.5) / 480 - 0.5) < 0.25),
        ]:
            both = stable & region
            yield dict(
                sequence=seq,
                source=i,
                target=j,
                source_time=t0,
                target_time=t1,
                zone=name,
                global_points=int((valid & region).sum()),
                common_points=int(both.sum()),
                unconverged=int((valid & sup & ~conv & region).sum()),
                target_shift_px=err[both].mean() if both.any() else "",
                global_motion_px=np.linalg.norm(truth[both], axis=1).mean()
                if both.any()
                else "",
            )
        if smoke:
            return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/tum-fr3"))
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    for seq in SPLITS[a.split]:
        dest = a.output / (seq + ".csv")
        if not dest.exists():
            write_rows(
                dest, rows(a.data / ("rgbd_dataset_freiburg3_" + seq), seq, a.smoke)
            )
        print(seq, flush=True)
        if a.smoke:
            break
