"""Measure recoverable global-time camera EPE after compensating observed motion."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from confirmation import write_rows
from selection_dev import estimates
from flow_baselines import predictor
from tum import RAYS, PIXELS, SPLITS, evaluation_pairs, projection
from tum_row_sensitivity import row_fields, shift_time, to_pose
from tum_row_time import Trajectory
from tum_relative_depth import fit, estimate_disparity
from ca_depth import WEIGHTS
from evaluate import robust
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


def rotation_shift(tr, t0, t1, observed):
    src, index = np.unique(PIXELS[:, 1], return_inverse=True)
    src_rot, _, ok0 = to_pose(tr, shift_time(t0, src))
    target_rows = (PIXELS + observed)[:, 1].clip(0, 479)
    dst_rot, _, ok1 = to_pose(tr, shift_time(t1, target_rows))
    center, _ = tr.pose(np.array([t0, t1]))
    center_uv = projection((center[1].inv() * center[0]).apply(RAYS))
    world = Rotation.from_quat(src_rot.as_quat()[index]).apply(RAYS)
    shifted_uv = projection(dst_rot.inv().apply(world))
    return shifted_uv - center_uv, ok0[index] & ok1


def rows(folder, seq, sea, processor, depth, a):
    tr = Trajectory(np.loadtxt(folder / "groundtruth.txt"))
    for _, i, j, t0, t1, paths, xyz, gt, valid, _ in evaluation_pairs(
        folder, gaps=(3,)
    ):
        images = [cv2.imread(str(p)) for p in paths]
        tic = perf_counter()
        dense, _, _ = estimates(sea, images, PIXELS, a.device)
        disparity = estimate_disparity(images[0], processor, depth, a.device)
        inference_ms = (perf_counter() - tic) * 1000
        rs, support, converged = row_fields(tr, xyz, gt, t0, t1)
        delta = rs - gt
        rotation, rot_support = rotation_shift(tr, t0, t1, dense)
        common = valid & support & converged & rot_support
        if common.sum() < 12:
            raise ValueError((seq, i))
        perm = np.zeros_like(delta)
        perm[common] = np.random.default_rng([2309, i, j]).permutation(delta[common])
        for name, correction in [
            ("none", np.zeros_like(delta)),
            ("oracle", delta),
            ("negative", -delta),
            ("permuted", perm),
            ("rotation", rotation),
        ]:
            obs = dense - correction
            plane = robust(PIXELS[common], (PIXELS + obs)[common], 1.0)
            fallback = plane is None
            if fallback:
                plane = np.eye(3)
            fitted, fail = fit(PIXELS, obs, disparity, common, plane)
            for family, field in [("dense", obs), ("projective", fitted)]:
                e = np.linalg.norm(field[common] - gt[common], axis=1)
                er = np.linalg.norm((field + correction)[common] - rs[common], axis=1)
                if not np.isfinite(e).all() or not np.isfinite(er).all():
                    raise ValueError((seq, i, name))
                yield dict(
                    sequence=seq,
                    source=i,
                    target=j,
                    source_time=t0,
                    target_time=t1,
                    method=family,
                    correction=name,
                    global_points=valid.sum(),
                    common_points=common.sum(),
                    global_epe=e.mean(),
                    row_epe=er.mean(),
                    delta_residual=np.linalg.norm(
                        (correction - delta)[common], axis=1
                    ).mean(),
                    fallback=(fallback or fail) if family == "projective" else False,
                    input_ms=inference_ms,
                    device=a.device,
                )
        if a.smoke:
            return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/tum-fr3"))
    p.add_argument("--split", choices=SPLITS, default="dev")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    a.output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        sea = predictor("sea_uncertainty", a.device)
        depth = (
            AutoModelForDepthEstimation.from_pretrained(WEIGHTS, local_files_only=True)
            .to(a.device)
            .eval()
        )
        proc = AutoImageProcessor.from_pretrained(
            WEIGHTS, local_files_only=True, use_fast=False
        )
        for seq in SPLITS[a.split]:
            dest = a.output / (seq + ".csv")
            if not dest.exists():
                write_rows(
                    dest,
                    rows(
                        a.data / ("rgbd_dataset_freiburg3_" + seq),
                        seq,
                        sea,
                        proc,
                        depth,
                        a,
                    ),
                )
            print(seq, flush=True)
            if a.smoke:
                break
