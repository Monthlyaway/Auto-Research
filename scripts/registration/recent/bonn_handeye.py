"""Calibrate the camera-to-marker transform on static images and replay it on a second recording."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from bonn_geometry import K, ROS, MARKER_FROM_CAMERA, depth, points, rgb
from confirmation import write_rows
from bonn_geometry import records
from tum_timing import tracks


MODES = {
    "published": [],
    "scale": [6],
    "rotation": [0, 1, 2],
    "rigid": list(range(6)),
    "similarity": list(range(7)),
}


def correction(params):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_rotvec(params[:3]).as_matrix() * np.exp(params[6])
    transform[:3, 3] = params[3:6]
    return ROS @ MARKER_FROM_CAMERA @ transform


def collect(folder, smoke):
    times, colors, depths, poses, _, valid_depth = records(folder)
    valid = np.logical_and.reduce(
        [records(folder, delta / 1000)[4] for delta in [-40, -20, 0, 20, 40]]
    )
    pair_ids, relative, coords, observed, index = [], [], [], [], []
    for i in range(0, len(times) - 3, 4):
        j = i + 3
        if not (valid[i] and valid[j] and valid_depth[i]):
            continue
        frames = [
            cv2.cvtColor(rgb(folder / colors[k]), cv2.COLOR_BGR2GRAY) for k in (i, j)
        ]
        tr = tracks(*frames)
        if tr is None:
            continue
        p, q = tr
        x, y = np.rint(p).astype(int).T
        z = depth(folder / depths[i])[y, x]
        good = (z >= 0.4) & (z <= 6)
        if good.sum() < 12:
            continue
        index.extend([len(pair_ids)] * good.sum())
        coords.append(points(p[good], z[good]))
        observed.append(q[good])
        pair_ids.append(i)
        relative.append(np.linalg.solve(poses[j], poses[i]))
        if smoke and len(pair_ids) == 8:
            break
    if len(pair_ids) < 8:
        raise ValueError("Too few pairs")
    return (
        np.array(pair_ids),
        np.stack(relative),
        np.concatenate(coords),
        np.concatenate(observed),
        np.array(index),
    )


def residuals(params, rel, xyz, q, idx):
    handeye = correction(params)
    tf = np.linalg.inv(handeye) @ rel @ handeye
    y = np.einsum("nij,nj->ni", tf[idx, :3, :3], xyz) + tf[idx, :3, 3]
    uv = y @ K.T
    uv = uv[:, :2] / uv[:, 2:3].clip(min=1e-5)
    return uv - q


def fit(track_data):
    ids, rel, xyz, q, idx = track_data
    # Equal cap on tracks per pair so textured portions cannot dominate through count.
    fit_ids = np.arange(len(ids) // 2)
    pick = np.concatenate(
        [
            np.random.default_rng([23, int(ids[k])]).choice(
                z, min(len(z), 32), replace=False
            )
            for k in fit_ids
            if len(z := np.flatnonzero(idx == k))
        ]
    )
    bounds = np.array([0.70] * 3 + [0.25] * 3 + [np.log(2.0)])
    cfg = {}
    for name, active in MODES.items():
        params = np.zeros(7)
        if active:

            def objective(x):
                params[active] = x
                return residuals(params, rel, xyz[pick], q[pick], idx[pick]).ravel()

            opt = least_squares(
                objective,
                np.zeros(len(active)),
                bounds=(-bounds[active], bounds[active]),
                loss="soft_l1",
                f_scale=1.0,
                max_nfev=160,
            )
            if not opt.success:
                raise RuntimeError((name, opt.message))
            params[active] = opt.x
        cfg[name] = params.tolist()
    return dict(
        states=cfg,
        train_source_frames=ids[fit_ids].tolist(),
        train_tracks=len(pick),
        code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
    )


def rows(data, cfg, sequence):
    ids, rel, xyz, q, idx = data
    tr = set(cfg["train_source_frames"]) if sequence == "static_close_far" else set()
    for method, param in cfg["states"].items():
        e = np.linalg.norm(residuals(np.array(param), rel, xyz, q, idx), axis=1)
        for n, i in enumerate(ids):
            a = e[idx == n]
            if not np.isfinite(a).all():
                raise ValueError(method)
            yield dict(
                sequence=sequence,
                source=i,
                target=i + 3,
                split="calibration" if i in tr else "holdout",
                method=method,
                tracks=len(a),
                mean=a.mean(),
                median=np.median(a),
                within1=np.mean(a <= 1.0),
            )


def run(a):
    a.output.mkdir(exist_ok=True, parents=True)
    data = collect(a.data / ("rgbd_bonn_" + a.sequence), a.smoke)
    params = a.output / "fit.json"
    if a.sequence == "static_close_far":
        cfg = fit(data)
        temp = params.with_suffix(".tmp")
        temp.write_text(json.dumps(cfg, indent=2) + "\n")
        temp.replace(params)
    else:
        cfg = json.loads(params.read_text())
        if cfg["code_sha"] != sha256(Path(__file__).read_bytes()).hexdigest():
            raise ValueError("Different fit code")
    write_rows(a.output / (a.sequence + ".csv"), rows(data, cfg, a.sequence))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/bonn"))
    p.add_argument("--sequence", choices=["static_close_far", "static"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
