"""Evaluate the official RePoseD calibrated solver on frozen MADPose input caches."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import poselib

from tum import K, RAYS, PIXELS, SPLITS, evaluation_pairs, records

CAM = dict(
    model="PINHOLE", width=640, height=480, params=[K[0, 0], K[1, 1], K[0, 2], K[1, 2]]
)
RANSAC = dict(
    min_iterations=1000,
    max_iterations=1000,
    max_epipolar_error=2.0,
    max_reproj_error=16.0,
    seed=0,
    progressive_sampling=False,
    monodepth_weight_sampson=1.0,
)
BUNDLE = dict(loss_type="TRUNCATED_CAUCHY")
WHEEL_SHA = "509a74fd66d19a3f18d65be692b68a079232476a13b9f483787a106a7e624cb8"


def solve(p, q, z0, z1, shift):
    return poselib.estimate_monodepth_relative_pose(
        p, q, z0, z1, CAM, CAM, dict(**RANSAC, monodepth_estimate_shift=shift), BUNDLE
    )


def verify():
    xyz = np.random.default_rng(9).uniform([-1, -1, 2], [1, 1, 6], (120, 3))
    rot = cv2.Rodrigues(np.array([0.06, 0.09, -0.08]))[0]
    tr = np.array([0.3, -0.1, 0.2])
    target = xyz @ rot.T + tr

    def pixels(x):
        uv = x @ K.T
        return uv[:, :2] / uv[:, 2:]

    for shift in [False, True]:
        offsets = [0.35, 0.2] if shift else [0.0, 0.0]
        g, stats = solve(
            pixels(xyz),
            pixels(target),
            xyz[:, 2] - offsets[0],
            target[:, 2] / 1.5 - offsets[1],
            shift,
        )
        np.testing.assert_allclose(
            [g.shift1, g.shift2, g.scale], [*offsets, 1.5], atol=1e-7
        )
        np.testing.assert_allclose(g.pose.R, rot, atol=1e-7)
        np.testing.assert_allclose(g.pose.t, tr, atol=1e-7)
        if stats["num_inliers"] != len(xyz):
            raise ValueError("Synthetic known pose")
    print("Recovered both known poses, shifts and scale", flush=True)


def rows(a, seq):
    folder = a.data / ("rgbd_dataset_freiburg3_" + seq)
    _, _, _, poses, _, _ = records(folder)
    for _, i, j, t0, t1, _, _, truth, valid, vis in evaluation_pairs(folder, gaps=(3,)):
        rel = np.linalg.solve(poses[j], poses[i])
        with np.load(a.cache / seq / f"{i}-{j}.npz") as data:
            if (data["source_time"], data["target_time"]) != (t0, t1):
                raise ValueError((seq, i, j))
            for match in ["lg", "sea"]:
                p, q, z0, z1 = [
                    data[f"{match}_{k}"].astype(float)
                    for k in ["xy0", "xy1", "z0", "z1"]
                ]
                if not all(np.isfinite(x).all() for x in [p, q, z0, z1]):
                    raise ValueError((seq, i, match))
                for shift in [False, True]:
                    tic = perf_counter()
                    failed = True
                    inliers, iterations = 0, 0
                    if len(p) >= 3:
                        g, info = solve(p, q, z0, z1, shift)
                        r, t = g.pose.R, g.pose.t
                        scale, s0, s1 = g.scale, g.shift1, g.shift2
                        inliers, iterations = info["num_inliers"], info["iterations"]
                        failed = (
                            inliers < 3
                            or scale <= 0
                            or not (
                                np.isfinite(r).all()
                                and np.isfinite(t).all()
                                and np.isfinite([scale, s0, s1]).all()
                            )
                        )
                    ms = (perf_counter() - tic) * 1000
                    if failed:
                        r, t, scale, s0, s1 = np.eye(3), np.zeros(3), 1.0, 0.0, 0.0
                    xyz = RAYS * (data["depth_grid"].astype(float) + s0)[:, None]
                    v = (xyz @ r.T + t) @ K.T
                    flow = v[:, :2] / v[:, 2:].clip(min=1e-8) - PIXELS
                    e = np.linalg.norm(flow - truth, axis=1)
                    if not np.isfinite(e[valid]).all():
                        raise ValueError((seq, i, match, shift))
                    rdeg = np.degrees(
                        np.arccos(np.clip((np.trace(rel[:3, :3].T @ r) - 1) / 2, -1, 1))
                    )
                    tnorm = np.linalg.norm(t) * np.linalg.norm(rel[:3, 3])
                    axis = (
                        np.degrees(
                            np.arccos(np.clip(abs(t @ rel[:3, 3]) / tnorm, 0, 1))
                        )
                        if tnorm > 1e-12
                        else ""
                    )
                    yield dict(
                        sequence=seq,
                        source=i,
                        target=j,
                        source_time=t0,
                        target_time=t1,
                        method=match + ("_shift" if shift else "_scale"),
                        points=valid.sum(),
                        visible_points=vis.sum(),
                        epe=e[valid].mean(),
                        visible_epe=e[vis].mean() if vis.any() else "",
                        rotation_deg=rdeg,
                        translation_axis_deg=axis,
                        matches=len(p),
                        inliers=inliers,
                        iterations=iterations,
                        fallback=failed,
                        behind=(valid & (v[:, 2] <= 1e-8)).sum(),
                        shift0=s0,
                        shift1=s1,
                        scale=scale,
                        solve_ms=ms,
                        depth_ms=float(data["depth_ms"]),
                        matcher_ms=float(data[match + "_ms"]),
                    )
        if a.smoke:
            return


def main(a):
    verify()
    wheel = Path("artifacts/reposed-release/poselib-2.0.5-cp312-cp312-linux_x86_64.whl")
    if sha256(wheel.read_bytes()).hexdigest() != WHEEL_SHA:
        raise ValueError("Unexpected solver wheel")
    out = a.output
    out.mkdir(exist_ok=True, parents=True)
    cfg = dict(
        input=json.loads((a.cache / "config.json").read_text()),
        wheel_sha=WHEEL_SHA,
        smoke=a.smoke,
        code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        split=a.split,
        ransac=RANSAC,
        bundle=BUNDLE,
        poselib=poselib.__version__,
        numpy=np.__version__,
        opencv=cv2.__version__,
    )
    meta = out / "config.json"
    if meta.exists() and json.loads(meta.read_text()) != cfg:
        raise ValueError(meta)
    meta.write_text(json.dumps(cfg, indent=2) + "\n")
    for seq in SPLITS[a.split]:
        dest = out / (seq + ".csv")
        if not dest.exists():
            tmp = dest.with_suffix(".partial.csv")
            with tmp.open("w") as f:
                writer = None
                for row in rows(a, seq):
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                if writer is None:
                    raise ValueError(seq)
            tmp.replace(dest)
        print(seq, flush=True)
        if a.smoke:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--cache", default=Path("outputs/madpose-input-large-dev"), type=Path
    )
    p.add_argument("--data", default=Path("data/tum-fr3"), type=Path)
    p.add_argument("--split", default="dev", choices=SPLITS)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    cv2.setNumThreads(1)
    main(p.parse_args())
