"""Evaluate the fixed TUM RGB geometry estimator on published camera benchmarks."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from camera import point_errors
from ca_data import frames, selected
from confirmation import write_rows
from flow_baselines import metrics
from tum import fit_pose
from tum_da3 import predictor


def dense_estimator(height, width):
    y, x = np.mgrid[:height, :width]
    pixels = np.column_stack((x.ravel(), y.ravel()))
    grid = ((x % 8 == 4) & (y % 8 == 4)).ravel()

    def grid_fit(xyz, flow, intrinsic, keep, pixels):
        return fit_pose(xyz, flow, intrinsic, keep & grid, pixels=pixels)

    model = predictor(pixels, x, y, grid_fit)

    def fields(images):
        if any(im.shape != (height, width, 3) for im in images):
            raise ValueError("Inconsistent input dimensions")
        out = {}
        for name, field, ms, failed in model(images, None):
            if not np.isfinite(field).all():
                raise ValueError(name)
            out[name] = (field.reshape(height, width, 2), ms, failed)
        return out

    return fields


def ghof(args):
    dataset = np.load("data/modern/camflow/GHOF-Cam.npy", allow_pickle=True)
    if len(dataset) != 254:
        raise ValueError(len(dataset))
    estimate = dense_estimator(*dataset[0]["img1"].shape[:2])

    def rows():
        for i, item in enumerate(dataset[:2] if args.smoke else dataset):
            for name, (f, ms, failed) in estimate([item["img1"], item["img2"]]).items():
                yield dict(
                    sample=i,
                    category=item["split"],
                    method=name,
                    ms=ms,
                    fallback=failed,
                    **metrics(f, item),
                )

    dst = args.output / "ghof.csv"
    if not dst.exists():
        write_rows(dst, rows())


def ca(args):
    estimate = dense_estimator(360, 640)

    def rows(paths, video, group, split):
        anns = [np.load(p, allow_pickle=True).item() for p in paths]
        folder = frames(video, {a[k] for a in anns for k in ("path1", "path2")})
        for path, ann in zip(paths, anns):
            images = [
                cv2.resize(cv2.imread(str(folder / ann[k])), (640, 360))
                for k in ("path1", "path2")
            ]
            forward, backward = estimate(images), estimate(images[::-1])
            for name, (f, ms, failed) in forward.items():
                b, bms, bfailed = backward[name]
                directed, pme = point_errors(
                    "generic",
                    np.asarray(ann["matche_pts"][:6]),
                    dict(
                        flow_f=torch.from_numpy(f)[None],
                        flow_b=torch.from_numpy(b)[None],
                    ),
                )
                yield dict(
                    group=group,
                    video=video,
                    split=split,
                    pair=path.stem,
                    method=name,
                    error_px=directed,
                    min_direction_px=pme,
                    ms=ms + bms,
                    forward_fallback=failed,
                    backward_fallback=bfailed,
                )

    for split in ("dev", "test"):
        for group, video, paths in selected(split, 0):
            dest = args.output / (video + ".csv")
            if not dest.exists():
                write_rows(
                    dest, rows(paths[:2] if args.smoke else paths, video, group, split)
                )
            print(split, video, flush=True)
            if args.smoke:
                return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["ghof", "ca"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    with torch.inference_mode():
        (ghof if a.dataset == "ghof" else ca)(a)
