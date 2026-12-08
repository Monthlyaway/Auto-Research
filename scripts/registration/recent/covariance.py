"""Use RoMa v2's paired precision predictions for homography refinement."""

import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import scenes, read_image, warp, corner_error
from evaluate import robust
from ncc import parameterize, jacobian
from order import select_order


def covariance(precision, shape):
    # The released precise model uses a square prediction canvas. A shared
    # scalar cancels in the within-pair normalization below.
    L, V = np.linalg.eigh(precision.astype(np.float64))
    cov = (V * (1 / np.maximum(L, 1e-4))[:, None, :]) @ V.transpose(0, 2, 1)
    scale = np.asarray(shape[::-1]) / 1280
    return cov * scale[:, None] * scale[None, :]


def refit(a, b, ca, cb, base, shape, weighting, balance=False):
    keep = np.linalg.norm(warp(a, base) - b, axis=1) <= 3.0
    if keep.sum() < 8:
        return base
    a, b, ca, cb = a[keep], b[keep], ca[keep], cb[keep]
    coord = parameterize(shape)
    inv = np.linalg.inv(coord)
    mat = coord @ base @ inv
    mat /= mat[2, 2]
    if balance:
        cells = np.clip((a / np.array(shape[::-1]) * 6).astype(int), 0, 5)
        _, ids, counts = np.unique(
            cells, axis=0, return_counts=True, return_inverse=True
        )
        area = 1 / counts[ids]
    else:
        area = np.ones(len(a))
    for _ in range(6):
        H = inv @ mat @ coord
        q = warp(a, H)
        r = q - b
        if weighting == "uniform":
            P = np.broadcast_to(np.eye(2), (len(a), 2, 2))
        else:
            depth = a @ H[2, :2] + H[2, 2]
            D = (H[:2, :2][None] - q[:, :, None] * H[None, 2:3, :2]) / depth[
                :, None, None
            ]
            P = np.linalg.inv(cb + D @ ca @ D.transpose(0, 2, 1))
            scalar = np.sqrt(np.linalg.det(P))
            if weighting == "scalar":
                P = scalar[:, None, None] * np.eye(2)
            P = P / max(1e-12, np.median(scalar))
        r2 = np.einsum("ni,nij,nj->n", r, P, r)
        info = P * (area / (1 + r2 / (1.5**2)))[:, None, None]
        G = jacobian(a, q, mat, coord)
        PG = info @ G
        step = np.linalg.lstsq(
            np.einsum("nki,nkj->ij", G, PG), np.einsum("nki,nk->i", PG, r), rcond=1e-10
        )[0]
        mat.flat[:8] -= step
        if np.max(abs(step)) < 1e-7:
            break
    return inv @ mat @ coord


def run(args):
    root = Path("outputs/matches") / args.matcher / "cuda"
    out = Path(args.output)
    tmp = out.with_suffix(".partial.csv")
    cv2.setNumThreads(1)
    with tmp.open("w") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["scene", "frame", "matcher", "method", "corner_px", "ms"],
        )
        writer.writeheader()
        for scene in scenes(args.split):
            im0, S0 = read_image(scene, 1)
            for frame in range(2, 7):
                im1, S1 = read_image(scene, frame)
                gt = S1 @ np.loadtxt(scene / f"H_1_{frame}") @ np.linalg.inv(S0)
                with np.load(root / scene.name / f"{frame}.npz") as d:
                    a, b = d["pts0"], d["pts1"]
                    p0, p1 = d["precision_a_release"], d["precision_b_release"]
                t = perf_counter()
                H = robust(a, b, 3.0)
                base_ms = (perf_counter() - t) * 1000
                for method in [
                    "base",
                    "uniform",
                    "scalar",
                    "full",
                    "spatial_full",
                    "order_full",
                ]:
                    t = perf_counter()
                    model = H
                    if H is not None and method != "base":
                        if method == "order_full":
                            model = select_order(a, b, H, im0.shape)
                        if model is H:
                            ca, cb = (
                                covariance(p0, im0.shape),
                                covariance(p1, im1.shape),
                            )
                            model = refit(
                                a,
                                b,
                                ca,
                                cb,
                                H,
                                im0.shape,
                                method,
                                balance=method == "spatial_full",
                            )
                    writer.writerow(
                        dict(
                            scene=scene.name,
                            frame=frame,
                            matcher=args.matcher,
                            method=method,
                            corner_px=corner_error(model, gt, im0.shape),
                            ms=base_ms + (perf_counter() - t) * 1000,
                        )
                    )
            stream.flush()
    tmp.replace(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--matcher", choices=["romav2_precise", "romav2_precise_native"], required=True
    )
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--output", required=True)
    run(p.parse_args())
