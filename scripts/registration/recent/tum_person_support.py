"""Test whether removing human tracks from a two-frame camera fit helps full-field EPE."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torchvision.models.segmentation import (
    deeplabv3_resnet50,
    DeepLabV3_ResNet50_Weights,
)
from torchvision.transforms.functional import to_pil_image

from confirmation import write_rows
from flow_baselines import predictor
from selection_dev import estimates
from tum import X, Y, PIXELS, SPLITS, evaluation_pairs
from tum_relative_depth import estimate_disparity, fit
from ca_depth import WEIGHTS
from evaluate import robust
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


def variants(flow, signals, mask, i, j):
    observed = PIXELS + flow
    for depth_source, (disp, valid) in signals.items():
        shuffled = valid.copy()
        shuffled[valid] = np.random.default_rng([2309, i, j]).permutation(~mask[valid])
        for name, keep in [
            ("all", valid),
            ("outside_person", valid & ~mask),
            ("same_count", shuffled),
        ]:
            failed = keep.sum() < 12
            if failed:
                keep = valid
            begin = perf_counter()
            plane = robust(PIXELS[keep], observed[keep], 1.0)
            if plane is None:
                plane = np.eye(3)
                failed = True
            field, fallback = fit(PIXELS, flow, disp, keep, plane)
            yield (
                name,
                depth_source,
                field,
                failed or fallback,
                int(keep.sum()),
                (perf_counter() - begin) * 1000,
            )


def run(a):
    torch.hub.set_dir(str(Path("checkpoints/hub").resolve()))
    weights = DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1
    model = deeplabv3_resnet50(weights=weights).to(a.device).eval()
    processor = weights.transforms()
    person = weights.meta["categories"].index("person")
    sea = predictor("sea_uncertainty", a.device)
    depth = (
        AutoModelForDepthEstimation.from_pretrained(WEIGHTS, local_files_only=True)
        .to(a.device)
        .eval()
    )
    proc = AutoImageProcessor.from_pretrained(
        WEIGHTS, local_files_only=True, use_fast=False
    )
    a.output.mkdir(parents=True, exist_ok=True)
    for seq in SPLITS[a.split]:

        def rows():
            folder = a.data / ("rgbd_dataset_freiburg3_" + seq)
            for _, i, j, t0, t1, files, xyz, truth, valid, _ in evaluation_pairs(
                folder, gaps=(3,)
            ):
                imgs = [cv2.imread(str(f)) for f in files]
                tic = perf_counter()
                flow, plane, _ = estimates(sea, imgs, PIXELS, a.device)
                flow_ms = (perf_counter() - tic) * 1000
                tic = perf_counter()
                disp = estimate_disparity(imgs[0], proc, depth, a.device)
                depth_ms = (perf_counter() - tic) * 1000
                tic = perf_counter()
                inp = processor(to_pil_image(cv2.cvtColor(imgs[0], cv2.COLOR_BGR2RGB)))[
                    None
                ].to(a.device)
                logits = model(inp)["out"]
                logits = torch.nn.functional.interpolate(
                    logits, size=imgs[0].shape[:2], mode="bilinear", align_corners=False
                )
                mask = logits.argmax(1)[0].cpu().numpy()[Y, X].ravel() == person
                mask_ms = (perf_counter() - tic) * 1000
                z = xyz[:, 2]
                measured = (z >= 0.4) & (z <= 6)
                invz = np.divide(1.0, z, out=np.zeros_like(z), where=measured)
                ones = np.ones(len(z), bool)
                signals = {
                    "flat": (np.zeros_like(disp), ones),
                    "pred": (disp, ones),
                    "sensor": (invz, measured),
                }
                for name, signal, field, failed, count, fit_ms in variants(
                    flow, signals, mask, i, j
                ):
                    error = np.linalg.norm(field - truth, axis=1)
                    if not np.isfinite(error[valid]).all():
                        raise ValueError((seq, i, j, name, signal))
                    human = valid & mask
                    other = valid & ~mask
                    yield dict(
                        sequence=seq,
                        source=i,
                        target=j,
                        source_time=t0,
                        target_time=t1,
                        fit_support=name,
                        depth=signal,
                        points=valid.sum(),
                        fit_points=count,
                        person_fraction=mask.mean(),
                        person_points=human.sum(),
                        other_points=other.sum(),
                        epe=error[valid].mean(),
                        person_epe=error[human].mean() if human.any() else "",
                        other_epe=error[other].mean() if other.any() else "",
                        fallback=bool(failed),
                        flow_plane_ms=flow_ms,
                        depth_ms=depth_ms,
                        person_mask_ms=mask_ms,
                        fit_init_irls_ms=fit_ms,
                        device=a.device,
                    )
                if a.smoke:
                    return

        dest = a.output / (seq + ".csv")
        if not dest.exists():
            write_rows(dest, rows())
        print(seq, flush=True)
        if a.smoke:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/tum-fr3"))
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--split", choices=SPLITS, default="dev")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    with torch.inference_mode():
        run(a)
