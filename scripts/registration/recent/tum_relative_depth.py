"""Fit dense camera displacement with an uncalibrated plane-plus-disparity model."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from confirmation import write_rows
from flow_baselines import predictor
from selection_dev import estimates
from tum import PIXELS, SPLITS, X, Y, evaluation_pairs
from ca_depth import COORD, INV, WEIGHTS, depth_camera
from common import warp
from evaluate import robust


def fit(points, flow, disparity, fit_mask, initial):
    """Use the CA-Homo solver in its native pixel coordinates and score the full field."""
    base = warp(points, initial) - points
    lo, hi = np.quantile(disparity[fit_mask], [0.1, 0.9])
    disp = (disparity - lo) / max(hi - lo, 1e-4)
    model = depth_camera(
        points[fit_mask], (points + flow)[fit_mask], disp[fit_mask], initial
    )
    if model is None:
        return base, True
    uv = warp(points, COORD)
    pred = np.column_stack((uv, np.ones(len(uv)), disp)) @ model.T
    z = pred[:, 2]
    if not np.isfinite(pred).all() or (z <= 1e-3).any():
        return base, True
    return warp(pred[:, :2] / z[:, None], INV) - points, False


def estimate_disparity(image, processor, model, device, y=Y, x=X):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    inp = processor(images=rgb, return_tensors="pt").pixel_values.to(device)
    out = model(pixel_values=inp).predicted_depth[:, None]
    full = (
        torch.nn.functional.interpolate(
            out, size=image.shape[:2], mode="bicubic", align_corners=False
        )[0, 0]
        .float()
        .cpu()
        .numpy()
    )
    return full[y, x].ravel().astype(np.float64)


def fields(dense, disparity, sensor, truth, valid):
    ones = np.ones(len(PIXELS), bool)
    measured = (sensor >= 0.4) & (sensor <= 6)
    invz = np.divide(1.0, sensor, out=np.zeros_like(sensor), where=measured)
    shuffled = np.random.default_rng(2309).permutation(disparity)
    for source, obs, support, signals in [
        ("sea", dense, ones, [("pred", disparity), ("shuffle", shuffled)]),
        ("sea_sensor", dense, measured, [("invz", invz)]),
        (
            "label",
            truth,
            valid,
            [("pred", disparity), ("invz", invz), ("shuffle", shuffled)],
        ),
    ]:
        H = robust(PIXELS[support], (PIXELS + obs)[support], 1.0)
        failed = H is None
        if failed:
            H = np.eye(3)
        # The very same iterative optimizer with zero disparity fits an ordinary plane.
        for name, disp in [("flat", np.zeros_like(disparity)), *signals]:
            start = perf_counter()
            field, fallback = fit(PIXELS, obs, disp, support, H)
            yield (
                f"{source}_{name}",
                field,
                fallback or failed,
                (perf_counter() - start) * 1000,
            )


def experiment(args):
    net = predictor("sea_uncertainty", args.device)
    processor = AutoImageProcessor.from_pretrained(
        WEIGHTS, use_fast=False, local_files_only=True
    )
    depth = (
        AutoModelForDepthEstimation.from_pretrained(WEIGHTS, local_files_only=True)
        .to(args.device)
        .eval()
    )

    def rows(seq):
        for n, (_, i, j, t0, t1, files, xyz, truth, valid, vis) in enumerate(
            evaluation_pairs(args.data / ("rgbd_dataset_freiburg3_" + seq), gaps=(3,))
        ):
            imgs = [cv2.imread(str(p)) for p in files]
            tic = perf_counter()
            d, plane, _ = estimates(net, imgs, PIXELS, args.device)
            ms_flow = (perf_counter() - tic) * 1000
            tic = perf_counter()
            disp = estimate_disparity(imgs[0], processor, depth, args.device)
            ms_depth = (perf_counter() - tic) * 1000
            for name, f, fail, ms in [
                ("sea_plane", plane, False, 0.0),
                *fields(d, disp, xyz[:, 2], truth, valid),
            ]:
                err = np.linalg.norm(f - truth, axis=1)
                if not np.isfinite(err[valid]).all():
                    raise ValueError((seq, i, name))
                yield dict(
                    sequence=seq,
                    source=i,
                    target=j,
                    source_time=t0,
                    target_time=t1,
                    method=name,
                    points=valid.sum(),
                    visible_points=vis.sum(),
                    epe=err[valid].mean(),
                    visible_epe=err[vis].mean() if vis.any() else "",
                    fallback=bool(fail),
                    sea_and_plane_ms=ms_flow,
                    disparity_ms=ms_depth,
                    irls_ms=ms,
                    device=args.device,
                )
            if args.smoke and n == 1:
                return

    args.output.mkdir(exist_ok=True, parents=True)
    for seq in SPLITS[args.split]:
        dest = args.output / (seq + ".csv")
        if not dest.exists():
            write_rows(dest, rows(seq))
        print(seq, flush=True)
        if args.smoke:
            return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/tum-fr3"))
    p.add_argument("--split", choices=SPLITS, default="dev")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    with torch.inference_mode():
        experiment(a)
