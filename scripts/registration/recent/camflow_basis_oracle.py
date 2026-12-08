"""Bound minimum camera EPE in the released CamFlow displacement subspace."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from confirmation import write_rows
from movi_camera import X as MOVI_X, Y as MOVI_Y
from movi_learn import paths
from tum import SPLITS, X as TUM_X, Y as TUM_Y, evaluation_pairs


def basis_grid(basis_file, shape, y, x):
    basis = torch.load(basis_file, weights_only=True, map_location="cpu")
    if basis.shape != (1, 24, 2 * 320 * 576):
        raise ValueError(basis.shape)
    fields = basis.double().reshape(24, 2, 320, 576)
    h, w = shape
    # Match CamFlow's if_rate=True component scaling before bilinear interpolation.
    scaled = (
        fields
        * torch.tensor([w / 576, h / 320], dtype=torch.float64)[None, :, None, None]
    )
    out = F.interpolate(scaled, size=shape, mode="bilinear", align_corners=True)
    return out[:, :, y.ravel(), x.ravel()].permute(2, 1, 0).double().numpy()


def solve(basis, truth):
    n = len(truth)
    original = basis.reshape(2 * n, -1)
    # Orthonormal coordinates preserve the span of near-dependent sampled maps.
    mat, singular, _ = np.linalg.svd(original, full_matrices=False)
    rank = int(
        np.sum(singular > singular[0] * max(original.shape) * np.finfo(float).eps)
    )
    mat = np.ascontiguousarray(mat[:, :rank])
    left = mat.T
    coef = left @ truth.ravel()
    ls = np.linalg.norm(truth - (mat @ coef).reshape(n, 2), axis=1).mean()
    for floor in [0.02] * 3 + [0.002] * 4 + [0.0002] * 5:
        residual = truth - (mat @ coef).reshape(n, 2)
        inv = 1.0 / np.maximum(np.linalg.norm(residual, axis=1), floor)
        weighted_t = mat.T * np.repeat(inv, 2)
        step = np.linalg.solve(weighted_t @ mat, weighted_t @ residual.ravel())
        coef += step
    predicted = (mat @ coef).reshape(n, 2)
    res = truth - predicted
    upper = np.linalg.norm(res, axis=1).mean()
    unit = res / np.maximum(np.linalg.norm(res, axis=1, keepdims=True), 1e-6)
    # For the dual max <truth,y>/n, constraints are B^T y=0 and ||y_i||<=1.
    # Alternating projections bring the normalized residual closer to their intersection.
    lower = 0.0
    for _ in range(12):
        unit -= (mat @ (left @ unit.ravel())).reshape(n, 2)
        scale = np.linalg.norm(unit, axis=1)
        feasible = unit / max(1.0, float(scale.max()))
        candidate = np.sum(feasible * truth) / n
        if (
            not np.isfinite(candidate)
            or candidate > upper + 1e-8
            or np.max(np.abs(mat.T @ feasible.ravel())) > 1e-8 * n
        ):
            raise ValueError("Invalid dual certificate")
        lower = max(lower, candidate)
        if upper - lower < 1e-3:
            break
        unit /= np.maximum(1.0, scale)[:, None]
    if upper > ls + 1e-5:
        # The LS coefficients are an independently attained feasible solution.
        upper = ls
    return dict(
        lower=lower, upper=upper, least_squares=ls, width=upper - lower, rank=rank
    )


def movi(folder, basis, name):
    with np.load(folder / (name + ".npz")) as f:
        truth = f["truth"].transpose(0, 2, 3, 1).reshape(12, -1, 2).astype(np.float64)
        valid = f["valid"].reshape(12, -1)
    for j, (t, v) in enumerate(zip(truth, valid)):
        yield dict(
            scene=name,
            source=2 * j,
            target=2 * j + 1,
            points=int(v.sum()),
            **solve(basis[v], t[v]),
        )


def tum(root, basis, name):
    for _, i, j, _, _, _, _, t, v, _ in evaluation_pairs(
        root / ("rgbd_dataset_freiburg3_" + name), gaps=(3,)
    ):
        yield dict(
            scene=name, source=i, target=j, points=int(v.sum()), **solve(basis[v], t[v])
        )


def run(args):
    args.output.mkdir(exist_ok=True, parents=True)
    spec = dict(
        dataset=args.dataset,
        basis_sha=sha256(args.basis.read_bytes()).hexdigest(),
        implementation_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        smoke=args.smoke,
        bound="mean Euclidean displacement error per valid point",
    )
    meta = args.output / "config.json"
    if meta.exists() and json.loads(meta.read_text()) != spec:
        raise ValueError(meta)
    meta.write_text(json.dumps(spec, indent=2) + "\n")
    if args.dataset == "movi":
        ids = [p.stem for p in paths(args.cache, "validation")]
        if len(ids) != 250:
            raise ValueError("Invalid MOVi split")
        b = basis_grid(args.basis, (256, 256), MOVI_Y, MOVI_X)
        get = lambda name: movi(args.cache / "validation", b, name)
    else:
        ids = SPLITS["dev"]
        b = basis_grid(args.basis, (480, 640), TUM_Y, TUM_X)
        get = lambda name: tum(args.tum, b, name)
    for name in ids[:1] if args.smoke else ids:
        dest = args.output / (name + ".csv")
        if not dest.exists():
            rows = get(name)
            write_rows(dest, [next(rows)] if args.smoke else rows)
    d = pd.concat(
        pd.read_csv(args.output / (name + ".csv"))
        for name in (ids[:1] if args.smoke else ids)
    )
    if (
        np.any(d.lower - 1e-8 > d.upper)
        or not np.isfinite(d[["upper", "lower"]]).all().all()
    ):
        raise ValueError("Invalid bracket")
    print(
        d.groupby("scene")[["lower", "upper", "least_squares"]].mean().mean(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["movi", "tum"])
    p.add_argument(
        "--basis", type=Path, default=Path("data/modern/camflow/basis_24.pt")
    )
    p.add_argument("--cache", type=Path, default=Path("outputs/movi-learn-cache-v1"))
    p.add_argument("--tum", type=Path, default=Path("data/tum-fr3"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    torch.set_num_threads(1)
    run(p.parse_args())
