"""Recover a row-exposure correction from RGB images near each frame timestamp."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from flow_baselines import predictor
from ca_depth import WEIGHTS
from common import warp
from confirmation import write_rows
from evaluate import robust
from selection_dev import estimates
from tum import PIXELS, SPLITS, evaluation_pairs
from tum_relative_depth import estimate_disparity, fit
from tum_timing import tracks

READOUT = 0.024
ONES = np.ones(len(PIXELS), dtype=bool)


def row_offset(y):
    return READOUT * ((y.clip(0, 479) + 0.5) / 480 - 0.5)


def push_forward(matrix, points, velocity):
    # Differential of a homography applied to a vector in source image coordinates.
    uv = warp(points, matrix)
    den = points @ matrix[2, :2] + matrix[2, 2]
    return (
        velocity @ matrix[:2, :2].T - uv * (velocity @ matrix[2, :2])[:, None]
    ) / den[:, None]


def velocities(frames, times, center, toward, points):
    estimates = {}
    for k in (center - 1, center + 1):
        if k not in frames:
            continue
        correspondences = tracks(frames[center], frames[k])
        hom = robust(*correspondences, 1.0) if correspondences is not None else None
        if hom is not None:
            shift = warp(points, hom) - points
            if np.isfinite(shift).all():
                estimates[k] = shift
    zero = np.zeros_like(points)
    inward = estimates.get(toward, zero) / (times[toward] - times[center])
    if len(estimates) == 2:
        both = (estimates[center + 1] - estimates[center - 1]) / (
            times[center + 1] - times[center - 1]
        )
    elif estimates:
        k, value = next(iter(estimates.items()))
        both = value / (times[k] - times[center])
    else:
        both = zero
    return inward, both, len(estimates), toward in estimates


def predict(folder, colors, times, i, j, sea, processor, model):
    start = perf_counter()
    images = [cv2.imread(str(folder / colors[k])) for k in (i, j)]
    d, _, _ = estimates(sea, images, PIXELS, "cuda")
    disp = estimate_disparity(images[0], processor, model, "cuda")
    h = robust(PIXELS, PIXELS + d, 1.0)
    base_ms = (perf_counter() - start) * 1000
    initial_missing = h is None
    if initial_missing:
        h = np.eye(3)
    start = perf_counter()
    query = PIXELS + d
    src_time = row_offset(PIXELS[:, 1])[:, None]
    dst_time = row_offset(query[:, 1])[:, None]
    elapsed = times[j] - times[i]
    ratio = 1 + (dst_time - src_time) / elapsed
    if ratio.min() <= 0:
        raise ValueError("Non-positive exposure interval")
    constant = d - d / ratio
    pair_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    available = {k for k in [i - 1, i, i + 1, j - 1, j, j + 1] if 0 <= k < len(colors)}
    frames = {
        k: (
            cv2.cvtColor(images[0 if k == i else 1], cv2.COLOR_BGR2GRAY)
            if k in [i, j]
            else cv2.cvtColor(cv2.imread(str(folder / colors[k])), cv2.COLOR_BGR2GRAY)
        )
        for k in available
    }
    vs, cs, ns, inward_s = velocities(frames, times, i, i + 1, PIXELS)
    vt, ct, nt, inward_t = velocities(frames, times, j, j - 1, query)
    four = vt * dst_time - push_forward(h, PIXELS, vs) * src_time
    center = ct * dst_time - push_forward(h, PIXELS, cs) * src_time
    neighbor_ms = (perf_counter() - start) * 1000
    # Both neighborhood variants share track extraction in this joint evaluation.
    for name, corr, extra in [
        ("none", np.zeros_like(d), 0),
        ("pair_cv", constant, pair_ms),
        ("inner", four, neighbor_ms),
        ("central", center, neighbor_ms),
        ("central_negative", -center, neighbor_ms),
    ]:
        start = perf_counter()
        obs = d - corr
        hh = h if name == "none" else robust(PIXELS, PIXELS + obs, 1.0)
        field, fail = fit(PIXELS, obs, disp, ONES, np.eye(3) if hh is None else hh)
        ms = (perf_counter() - start) * 1000
        for method, f, cost in [
            ("dense", obs, base_ms + extra),
            ("projective", field, base_ms + extra + ms),
        ]:
            yield (
                method,
                name,
                f,
                corr,
                dict(
                    pair_inputs_ms=base_ms,
                    correction_ms=extra,
                    combined_ms=cost,
                    neighboring_homographies=ns + nt,
                    inner_missing=int(not inward_s) + int(not inward_t),
                    fallback=bool(initial_missing or hh is None or fail),
                ),
            )


def run(a):
    out = a.output
    out.mkdir(exist_ok=True, parents=True)
    sea = predictor("sea_uncertainty")
    model = (
        AutoModelForDepthEstimation.from_pretrained(WEIGHTS, local_files_only=True)
        .cuda()
        .eval()
    )
    processor = AutoImageProcessor.from_pretrained(
        WEIGHTS, local_files_only=True, use_fast=False
    )
    for seq in SPLITS[a.split]:
        folder = a.data / ("rgbd_dataset_freiburg3_" + seq)
        names = np.loadtxt(folder / "rgb.txt", dtype=str)
        times, colors = names[:, 0].astype(float), names[:, 1]

        def rows():
            for _, i, j, t0, t1, _, _, truth, valid, visible in evaluation_pairs(
                folder, gaps=(3,)
            ):
                if (times[i], times[j]) != (t0, t1):
                    raise ValueError((i, j))
                for method, name, field, corr, info in predict(
                    folder, colors, times, i, j, sea, processor, model
                ):
                    err = np.linalg.norm(field - truth, axis=1)
                    if not np.isfinite(field).all():
                        raise ValueError((seq, i, name))
                    yield dict(
                        sequence=seq,
                        source=i,
                        target=j,
                        source_time=t0,
                        target_time=t1,
                        method=method,
                        correction=name,
                        points=valid.sum(),
                        visible_points=visible.sum(),
                        epe=err[valid].mean(),
                        visible_epe=err[visible].mean() if visible.any() else "",
                        correction_px=np.linalg.norm(corr[valid], axis=1).mean(),
                        **info,
                    )
                if a.smoke:
                    return

        path = out / (seq + ".csv")
        if not path.exists():
            write_rows(path, rows())
        print(seq, flush=True)
        if a.smoke:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/tum-fr3"))
    p.add_argument("--split", choices=SPLITS, default="dev")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    with torch.inference_mode():
        run(a)
