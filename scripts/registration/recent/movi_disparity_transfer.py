"""Transfer the validation-selected disparity-centered readout to captured TUM pairs."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ca_depth import WEIGHTS
from confirmation import write_rows
from flow_baselines import predictor
from movi_disparity_cache import disparity_candidate
from movi_learn_cache import feature_maps
from movi_transfer import load_model
from selection_dev import estimates
from tum import PIXELS, SPLITS, X, evaluation_pairs
from tum_relative_depth import estimate_disparity


def run(a):
    model = load_model(a.run, "cuda")
    sea = predictor("sea_uncertainty")
    depth = (
        AutoModelForDepthEstimation.from_pretrained(WEIGHTS, local_files_only=True)
        .cuda()
        .eval()
    )
    proc = AutoImageProcessor.from_pretrained(
        WEIGHTS, local_files_only=True, use_fast=False
    )
    a.output.mkdir(parents=True, exist_ok=True)
    for seq in SPLITS[a.split]:

        def rows():
            folder = a.data / ("rgbd_dataset_freiburg3_" + seq)
            for _, i, j, t0, t1, paths, _, truth, valid, vis in evaluation_pairs(
                folder, gaps=(3,)
            ):
                imgs = [cv2.imread(str(p)) for p in paths]
                tic = perf_counter()
                d, p, u = estimates(sea, imgs, PIXELS, "cuda")
                disp = estimate_disparity(imgs[0], proc, depth, "cuda")
                anchor, fail = disparity_candidate(PIXELS, d, disp)
                anchor_ms = (perf_counter() - tic) * 1000
                x = feature_maps(*imgs, d, p, u, PIXELS, X.shape)
                rd, rp = d - anchor, p - anchor
                x[:2] = np.arcsinh(rd.T.reshape(2, *X.shape))
                dt, pt = [
                    torch.from_numpy(f.T.reshape(1, 2, *X.shape)).cuda()
                    for f in (rd, rp)
                ]
                inp = torch.from_numpy(x[None].astype(np.float16)).cuda()
                field = anchor + model(inp, dt, pt)[0].permute(
                    1, 2, 0
                ).cpu().numpy().reshape(-1, 2)
                elapsed = (perf_counter() - tic) * 1000
                for name, f, ms in [
                    ("disparity", anchor, anchor_ms),
                    (a.run.name, field, elapsed),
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
                        ms=ms,
                        fallback=fail,
                    )
                if a.smoke:
                    return

        out = a.output / (seq + ".csv")
        if not out.exists():
            write_rows(out, rows())
        print(seq, flush=True)
        if a.smoke:
            return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True, choices=SPLITS)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--data", default=Path("data/tum-fr3"), type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    with torch.inference_mode():
        run(a)
