"""Estimate coefficients of the released CamFlow basis directly from SEA observations."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from camflow_basis_oracle import basis_grid
from confirmation import write_rows
from movi_learn import paths
from movi_camera import X as MX, Y as MY
from tum import evaluation_pairs, PIXELS, SPLITS, X, Y


class Subspace:
    def __init__(self, basis):
        mat = basis.reshape(-1, basis.shape[-1])
        q, s, _ = np.linalg.svd(mat, full_matrices=False)
        if s[-1] / s[0] < 1e-12:
            raise ValueError("Degenerate flow basis")
        self.q = np.ascontiguousarray(q)

    def robust(self, dense, plane):
        # Initialize at the projection of the observed SEA plane on this basis.
        obs = dense.ravel()
        q = self.q
        coef = q.T @ plane.ravel()
        for _ in range(8):
            residual = (obs - q @ coef).reshape(-1, 2)
            w = 1 / (1 + (residual * residual).sum(1) / 1.5**2)
            weighted = q.T * np.repeat(w, 2)
            step = np.linalg.solve(weighted @ q, weighted @ residual.ravel())
            coef += step
        return (q @ coef).reshape(-1, 2)


def evaluate(bases, d, p, t, v):
    # Observation-only fitting precedes metric masking.
    predictions = {"dense": d, "plane": p}
    for name, basis in bases.items():
        predictions[name] = basis.robust(d, p)
    for name, f in predictions.items():
        err = np.linalg.norm(f[v] - t[v], axis=1)
        if not np.isfinite(err).all():
            raise ValueError(name)
        yield dict(method=name, epe=err.mean(), points=int(v.sum()))


def movi(args):
    b = basis_grid(args.basis, (256, 256), MY, MX)
    basis = {"camflow_24_fit": Subspace(b), "camflow_8_fit": Subspace(b[:, :, :8])}
    folders = paths(args.cache, "validation")
    if len(folders) != 250:
        raise ValueError("Incomplete validation")
    for f in folders[:1] if args.smoke else folders:

        def rows():
            with np.load(f) as ex:
                d, p, t = [
                    ex[k].transpose(0, 2, 3, 1).reshape(12, -1, 2).astype(float)
                    for k in ["dense", "plane", "truth"]
                ]
                for j, v in enumerate(ex["valid"]):
                    for record in evaluate(basis, d[j], p[j], t[j], v.ravel()):
                        yield dict(
                            scene=f.stem, source=2 * j, target=2 * j + 1, **record
                        )
                    if args.smoke:
                        return

        dest = args.output / (f.stem + ".csv")
        if not dest.exists():
            write_rows(dest, rows())


def tum(args):
    from selection_dev import estimates
    from flow_baselines import predictor

    net = predictor("sea_uncertainty", args.device)
    basis = basis_grid(args.basis, (480, 640), Y, X)
    subspaces = {
        "camflow_24_fit": Subspace(basis),
        "camflow_8_fit": Subspace(basis[:, :, :8]),
    }
    for seq in SPLITS[args.split][:1] if args.smoke else SPLITS[args.split]:

        def rows():
            for _, i, j, _, _, im, _, t, v, _ in evaluation_pairs(
                args.data / ("rgbd_dataset_freiburg3_" + seq), gaps=(3,)
            ):
                images = [cv2.imread(str(path)) for path in im]
                d, p, _ = estimates(net, images, PIXELS, args.device)
                for record in evaluate(subspaces, d, p, t, v):
                    yield dict(scene=seq, source=i, target=j, **record)
                if args.smoke:
                    return

        dest = args.output / (seq + ".csv")
        if not dest.exists():
            write_rows(dest, rows())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["movi", "tum"])
    p.add_argument("--split", choices=list(SPLITS), default="dev", help="TUM partition")
    p.add_argument("--cache", type=Path, default=Path("outputs/movi-learn-cache-v1"))
    p.add_argument(
        "--basis", type=Path, default=Path("data/modern/camflow/basis_24.pt")
    )
    p.add_argument("--data", type=Path, default=Path("data/tum-fr3"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.dataset == "movi" and a.split != "dev":
        p.error("MOVi mode evaluates validation")
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    a.output.mkdir(exist_ok=True, parents=True)
    with torch.inference_mode():
        (movi if a.dataset == "movi" else tum)(a)
