"""Measure the task-level value of observed versus answer-aware correspondence Jacobians."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from hpatches import scenes, read_image, warp
from common import corner_error
from evaluate import robust
from summarize import auc
from confirmation import write_rows


def derivative(H, p):
    q = warp(p, H)
    z = p @ H[2, :2] + H[2, 2]
    return (H[:2, :2] - q[:, :, None] * H[2, :2]) / z[:, None, None]


def local_fit(H, a, b, maps, radius):
    # Keep the same robust point consensus for every comparison.
    keep = np.linalg.norm(warp(a, H) - b, axis=1) < 3.0
    if keep.sum() < 4:
        return H
    p, q = a[keep], b[keep]
    centers = (p.mean(0), q.mean(0))
    scale = max(np.linalg.norm(p - centers[0], axis=1).mean(), 1.0)
    norms = [
        np.array(
            [[1 / scale, 0, -c[0] / scale], [0, 1 / scale, -c[1] / scale], [0, 0, 1]]
        )
        for c in centers
    ]
    p, q = warp(p, norms[0]), warp(q, norms[1])
    A = maps[keep]
    x, y = p.T
    n = len(x)
    design = np.zeros((n, 2, 8))
    design[:, 0, 0:3] = np.column_stack((x, y, np.ones(n)))
    design[:, 1, 3:6] = design[:, 0, 0:3]
    design[:, :, 6:] = -q[:, :, None] * p[:, None, :]
    # For a local derivative L, H[:2,j] - q H[2,j] = L[:,j] * denominator.
    diff = np.zeros((n, 2, 2, 8))
    diff[:, 0, 0, 0] = diff[:, 0, 1, 1] = diff[:, 1, 0, 3] = diff[:, 1, 1, 4] = 1
    diff[:, :, :, 6:] = -A[:, :, :, None] * p[:, None, None, :]
    diff[:, :, 0, 6] -= q
    diff[:, :, 1, 7] -= q
    M = norms[1] @ H @ np.linalg.inv(norms[0])
    M = M / M[2, 2]
    for _ in range(5):
        z = p @ M[2, :2] + 1
        point_err = scale * np.linalg.norm(warp(p, M) - q, axis=1)
        w = (1 + (point_err / 1.5) ** 2) ** -0.5 / np.maximum(np.abs(z), 1e-5)
        X = (design * w[:, None, None]).reshape(-1, 8)
        Y = (q * w[:, None]).ravel()
        if radius:
            jac_err = radius * np.linalg.norm(derivative(M, p) - A, axis=(1, 2))
            jw = (radius / scale) * w / (1 + (jac_err / 1.5) ** 2) ** 0.5
            X = np.concatenate((X, (diff * jw[:, None, None, None]).reshape(-1, 8)))
            Y = np.concatenate((Y, (A * jw[:, None, None]).ravel()))
        coeff, _, rank, _ = np.linalg.lstsq(X, Y, rcond=1e-12)
        if rank < 8 or not np.isfinite(coeff).all():
            return H
        M = np.r_[coeff, 1].reshape(3, 3)
    return np.linalg.inv(norms[1]) @ M @ norms[0]


def experiment(args):
    keys = []
    for scene in scenes("dev"):
        im, S = read_image(scene, 1)
        for frame in range(2, 7):
            _, T = read_image(scene, frame)
            truth = T @ np.loadtxt(scene / f"H_1_{frame}") @ np.linalg.inv(S)
            with np.load(args.cache / scene.name / f"{frame}.npz") as data:
                a, b = data["pts0"], data["pts1"]
                J = derivative(truth, a)
                modes = {"gt_jacobian": J}
                if "affine" in data:
                    modes["predicted"] = data["affine"]
            start = perf_counter()
            base = robust(a, b, 3)
            base_ms = (perf_counter() - start) * 1000
            for mode, radius in [
                ("base", 0),
                ("point_refit", 0),
                *((m, r) for m in modes for r in (4, 16, 64)),
            ]:
                model = base
                t = perf_counter()
                if base is not None and mode != "base":
                    model = local_fit(base, a, b, modes.get(mode, J), radius)
                keys.append(
                    dict(
                        scene=scene.name,
                        frame=frame,
                        method=mode,
                        radius=radius,
                        corner_px=corner_error(model, truth, im.shape),
                        fit_ms=base_ms + 1000 * (perf_counter() - t),
                    )
                )
    write_rows(args.output, keys)
    for m, radius in sorted({(r["method"], r["radius"]) for r in keys}):
        for subset in ("all", "v"):
            x = [
                r["corner_px"]
                for r in keys
                if (r["method"], r["radius"]) == (m, radius)
                and (subset == "all" or r["scene"].startswith("v_"))
            ]
            print(m, radius, subset, auc(x).round(3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    experiment(args)
