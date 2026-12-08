"""Measure released MADPose relative pose and its implied full camera field on TUM."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import madpose
from madpose.utils import compute_pose_error

from confirmation import write_rows
from tum import K, PIXELS, SPLITS, evaluation_pairs, records

HOMOGENEOUS = np.column_stack((PIXELS, np.ones(len(PIXELS))))
CENTER = np.array([319.5, 239.5])


def options():
    opts = madpose.HybridLORansacOptions()
    opts.min_num_iterations = 100
    opts.max_num_iterations = 1000
    opts.final_least_squares = True
    opts.threshold_multiplier = 5.0
    opts.num_lo_steps = 4
    opts.squared_inlier_thresholds = [64.0, 4.0]
    opts.data_type_weights = [1.0, 1.0]
    opts.random_seed = 0
    cfg = madpose.EstimatorConfig()
    cfg.min_depth_constraint = True
    cfg.use_shift = True
    cfg.ceres_num_threads = 8
    return opts, cfg


def estimate(kind, p, q, z0, z1, minimum, opts, cfg):
    if len(p) < 8:
        return None
    if kind == "pnp":
        xyz = (np.column_stack((p, np.ones(len(p)))) @ np.linalg.inv(K).T) * z0[:, None]
        cv2.setRNGSeed(23)
        ok, r, t, inliers = cv2.solvePnPRansac(
            xyz,
            q,
            K,
            None,
            iterationsCount=500,
            reprojectionError=1.5,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None or len(inliers) < 6:
            return None
        idx = inliers.ravel()
        r, t = cv2.solvePnPRefineLM(xyz[idx], q[idx], K, None, r, t)
        return cv2.Rodrigues(r)[0], t.ravel(), K, 0.0, 1.0, 0.0, len(idx), -1
    if kind == "calibrated":
        pose, stats = madpose.HybridEstimatePoseScaleOffset(
            p, q, z0, z1, minimum, K, K, opts, cfg
        )
        intrinsic = K
    elif kind == "shared":
        pose, stats = madpose.HybridEstimatePoseScaleOffsetSharedFocal(
            p, q, z0, z1, minimum, CENTER, CENTER, opts, cfg
        )
        intrinsic = np.array(
            [[pose.focal, 0, CENTER[0]], [0, pose.focal, CENTER[1]], [0, 0, 1.0]]
        )
    else:
        raise ValueError(kind)
    if (
        stats.best_num_inliers < 1
        or not np.isfinite(intrinsic).all()
        or intrinsic[0, 0] <= 0
    ):
        return None
    return (
        pose.R(),
        pose.t().reshape(3),
        intrinsic,
        pose.offset0,
        pose.scale,
        pose.offset1,
        stats.best_num_inliers,
        stats.num_iterations_total,
    )


def rows(a, name, opts, cfg):
    folder = a.data / ("rgbd_dataset_freiburg3_" + name)
    _, _, _, poses, _, _ = records(folder)
    for _, i, j, t0, t1, _, _, truth, valid, visible in evaluation_pairs(
        folder, gaps=(3,)
    ):
        with np.load(a.cache / name / f"{i}-{j}.npz") as data:
            if data["source_time"] != t0 or data["target_time"] != t1:
                raise ValueError((name, i, j))
            relative = np.linalg.solve(poses[j], poses[i])
            depths = data["depth_grid"].astype(float)
            for matcher in ("sea", "lg"):
                p, q, z0, z1 = [
                    data[f"{matcher}_{key}"].astype(float)
                    for key in ("xy0", "xy1", "z0", "z1")
                ]
                for kind in a.kinds:
                    tic = perf_counter()
                    state = estimate(
                        kind, p, q, z0, z1, data["mins"].astype(float), opts, cfg
                    )
                    if state is not None:
                        r, t, intrinsic, o0, scale, o1, inliers, iters = state
                        state_ok = (
                            np.isfinite(r).all()
                            and np.isfinite(t).all()
                            and np.isfinite([o0, scale, o1]).all()
                        )
                    else:
                        state_ok = False
                    if not state_ok:
                        r, t, intrinsic, o0, scale, o1, inliers, iters = (
                            np.eye(3),
                            np.zeros(3),
                            K,
                            0.0,
                            1.0,
                            0.0,
                            0,
                            0,
                        )
                    world = (HOMOGENEOUS @ np.linalg.inv(intrinsic).T) * (depths + o0)[
                        :, None
                    ]
                    uv = (world @ r.T + t) @ intrinsic.T
                    field = uv[:, :2] / uv[:, 2:].clip(min=1e-8) - PIXELS
                    err = np.linalg.norm(field - truth, axis=1)
                    if not np.isfinite(err[valid]).all():
                        raise ValueError((name, i, j, matcher, kind))
                    solve_ms = (perf_counter() - tic) * 1000
                    t_err, r_err = (
                        compute_pose_error(relative, r, t)
                        if np.linalg.norm(t) > 1e-12
                        else (np.nan, compute_pose_error_rotation(relative, r))
                    )
                    yield dict(
                        sequence=name,
                        source=i,
                        target=j,
                        source_time=t0,
                        target_time=t1,
                        method=f"{matcher}_{kind}",
                        points=valid.sum(),
                        visible_points=visible.sum(),
                        epe=err[valid].mean(),
                        visible_epe=err[visible].mean() if visible.any() else "",
                        matches=len(p),
                        inliers=inliers,
                        iterations=iters,
                        fallback=not state_ok,
                        behind=int((valid & (uv[:, 2] <= 1e-8)).sum()),
                        offset0=o0,
                        offset1=o1,
                        scale=scale,
                        focal=intrinsic[0, 0],
                        rotation_deg=r_err,
                        translation_axis_deg=t_err,
                        translation_norm=np.linalg.norm(t),
                        solve_ms=solve_ms,
                        depth_ms=float(data["depth_ms"]),
                        matcher_ms=float(data[matcher + "_ms"]),
                    )
        if a.smoke:
            return


def compute_pose_error_rotation(relative, r):
    return np.degrees(
        np.arccos(np.clip((np.trace(relative[:3, :3].T @ r) - 1) / 2, -1, 1))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--data", type=Path, default=Path("data/tum-fr3"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--sequence")
    p.add_argument(
        "--kinds", nargs="+", choices=("pnp", "calibrated", "shared"),
        default=("pnp", "calibrated", "shared"),
    )
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    opts, cfg = options()
    if a.sequence and a.sequence not in SPLITS[a.split]:
        raise ValueError(a.sequence)
    for name in [a.sequence] if a.sequence else SPLITS[a.split]:
        dest = a.output / (name + ".csv")
        if not dest.exists():
            write_rows(dest, rows(a, name, opts, cfg))
        print(name, flush=True)
        if a.smoke:
            break
