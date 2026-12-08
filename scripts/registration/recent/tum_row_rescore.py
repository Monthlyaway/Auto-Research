"""Use the same RGB predictions and same support for global and row-timed TUM EPE."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from confirmation import write_rows
from flow_baselines import predictor
from selection_dev import estimates
from tum import X, PIXELS, SPLITS, evaluation_pairs, model_function
from ca_depth import WEIGHTS
from evaluate import robust
from movi_learn_cache import feature_maps
from movi_transfer import load_model
from tum_relative_depth import fit, estimate_disparity
from tum_row_sensitivity import row_fields
from tum_row_time import Trajectory
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


def sea_methods():
    sea = predictor("sea_uncertainty")
    depth = (
        AutoModelForDepthEstimation.from_pretrained(WEIGHTS, local_files_only=True)
        .cuda()
        .eval()
    )
    proc = AutoImageProcessor.from_pretrained(
        WEIGHTS, local_files_only=True, use_fast=False
    )
    runs = [
        Path("outputs/movi-learn-v1/spatial-89"),
        Path("outputs/movi-triangle/triangle-89"),
    ]
    models = {p.name: load_model(p, "cuda") for p in runs}
    eligible = np.ones(len(PIXELS), bool)

    def predict(images):
        d, p, u = estimates(sea, images, PIXELS, "cuda")
        yield "dense", d
        yield "plane", p
        disparity = estimate_disparity(images[0], proc, depth, "cuda")
        h = robust(PIXELS, PIXELS + d, 1.0)
        if h is None:
            h = np.eye(3)
        for name, signal in [
            ("sea_flat", np.zeros_like(disparity)),
            ("sea_pred", disparity),
        ]:
            field, _ = fit(PIXELS, d, signal, eligible, h)
            yield name, field
        features = torch.from_numpy(feature_maps(*images, d, p, u, PIXELS, X.shape))[
            None
        ].cuda()
        dt, pt = [
            torch.from_numpy(f.reshape(*X.shape, 2)).permute(2, 0, 1)[None].cuda()
            for f in (d, p)
        ]
        for name, model in models.items():
            field = model(features, dt, pt)[0].permute(1, 2, 0).cpu().numpy()
            yield name, field.reshape(-1, 2)

    return predict


def rows(root, seq, predict, smoke):
    folder = root / ("rgbd_dataset_freiburg3_" + seq)
    tr = Trajectory(np.loadtxt(folder / "groundtruth.txt"))
    for _, i, j, t0, t1, paths, xyz, truth, valid, _ in evaluation_pairs(
        folder, gaps=(3,)
    ):
        images = [cv2.imread(str(p)) for p in paths]
        preds = dict(predict(images))
        row_target, support, converged = row_fields(tr, xyz, truth, t0, t1)
        common = valid & support & converged
        if not common.any():
            raise ValueError((seq, i))
        for name, field in preds.items():
            original = np.linalg.norm(field - truth, axis=1)
            revised = np.linalg.norm(field[common] - row_target[common], axis=1)
            if not np.isfinite(original[valid]).all() or not np.isfinite(revised).all():
                raise ValueError((seq, i, name))
            yield dict(
                sequence=seq,
                source=i,
                target=j,
                source_time=t0,
                target_time=t1,
                method=name,
                original_points=valid.sum(),
                common_points=common.sum(),
                original_full=original[valid].mean(),
                global_epe=original[common].mean(),
                row_epe=revised.mean(),
            )
        if smoke:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--family", choices=["sea", "da3"], required=True)
    p.add_argument("--data", type=Path, default=Path("data/tum-fr3"))
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    a.output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        if a.family == "sea":
            estimate = sea_methods()
        else:
            da3 = model_function("da3_sea")

            def estimate(images):
                for name, f, _, _ in da3(images, None):
                    yield name, f

        for seq in SPLITS[a.split]:
            output = a.output / (seq + ".csv")
            if not output.exists():
                write_rows(output, rows(a.data, seq, estimate, a.smoke))
            print(seq, flush=True)
            if a.smoke:
                break
