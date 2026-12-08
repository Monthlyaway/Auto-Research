"""Ablate the estimated calibration and depth in two-image pose fitting on development."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from confirmation import write_rows
from tum import K, PIXELS, X, Y, SPLITS, evaluation_pairs, fit_pose
from tum_da3 import predictor


def variants(xyz, source_k, target_k, sea, sensor, pixels):
    depth = xyz[:, 2]
    # Translation and monocular depth have a common unknown scale.
    constant = np.full_like(depth, np.median(depth[depth > 0]))
    shared = (source_k + target_k) / 2
    shuffled = np.random.default_rng(2309).permutation(depth)
    choices = [
        ("pred_original", source_k, target_k, depth),
        ("pred_shared", shared, shared, depth),
        ("pred_fixed_K", K, K, depth),
        ("constant_fixed_K", K, K, constant),
        ("sensor_fixed_K", K, K, sensor[:, 2]),
        ("pred_shuffled", source_k, target_k, shuffled),
    ]
    for label, src, dst, z in choices:
        rays = np.column_stack((pixels, np.ones(len(z)))) @ np.linalg.inv(src).T
        good = (z >= 0.4) & (z <= 6) if label == "sensor_fixed_K" else z > 1e-6
        field, failed = fit_pose(rays * z[:, None], sea, dst, good, pixels=pixels)
        yield label, field, failed


def rows(folder, name, predict, smoke):
    for n, (_, i, j, t0, t1, paths, sensor, truth, valid, _) in enumerate(
        evaluation_pairs(folder, gaps=(3,))
    ):
        imgs = [cv2.imread(str(path)) for path in paths]
        g = predict(imgs, sensor)
        xyz, sk, tk, flow, direct, base_ms = next(g)
        for label, f, failed in [
            ("direct", direct, False),
            *variants(xyz, sk, tk, flow, sensor, PIXELS),
        ]:
            e = np.linalg.norm(f - truth, axis=1)[valid]
            if not np.isfinite(e).all():
                raise ValueError((name, i, j, label))
            yield dict(
                sequence=name,
                source=i,
                target=j,
                source_time=t0,
                target_time=t1,
                points=valid.sum(),
                method=label,
                epe=e.mean(),
                fallback=failed,
                source_fx=sk[0, 0],
                target_fx=tk[0, 0],
                source_fy=sk[1, 1],
                target_fy=tk[1, 1],
                extract_ms=base_ms,
            )
        if smoke and n == 1:
            return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/tum-fr3"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    a.output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        model = predictor(PIXELS, X, Y, fit_pose, return_inputs=True)
        for seq in SPLITS["dev"]:
            dst = a.output / (seq + ".csv")
            if not dst.exists():
                write_rows(
                    dst,
                    rows(
                        a.data / ("rgbd_dataset_freiburg3_" + seq), seq, model, a.smoke
                    ),
                )
            if a.smoke:
                break
