"""Measure consistency of annotation sets without using image or model predictions."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from ca_data import ROOT, selected


def affine_predict(p, q, held):
    X = np.column_stack((p, np.ones(len(p))))
    A, _, rank, _ = np.linalg.lstsq(X, q - p, rcond=None)
    if rank < 3:
        return None
    return held + np.column_stack((held, np.ones(len(held)))) @ A


def homography_predict(p, q, held):
    H, _ = cv2.findHomography(p, q, method=0)
    if H is None:
        return None
    homogeneous = np.column_stack((held, np.ones(len(held)))) @ H.T
    if np.any(np.abs(homogeneous[:, 2]) < 1e-9):
        return None
    return homogeneous[:, :2] / homogeneous[:, 2:]


def audit(pts):
    p, q = pts[:, 0], pts[:, 1]
    d = q - p
    out = {"median_motion_px": np.median(np.linalg.norm(d, axis=1))}
    for name, fit in [
        ("translation", lambda p, q, held: held + np.mean(q - p, axis=0)),
        ("affine", affine_predict),
        ("projective", homography_predict),
    ]:
        pred = fit(p, q, p)
        out[name + "_fit"] = (
            None if pred is None else np.linalg.norm(q - pred, axis=1).mean()
        )
        leave = []
        for i in range(len(p)):
            mask = np.arange(len(p)) != i
            pred = fit(p[mask], q[mask], p[i : i + 1])
            if pred is not None:
                leave.append(np.linalg.norm(q[i] - pred[0]))
        out[name + "_loo"] = np.mean(leave) if len(leave) == len(p) else None
    return out


def run(args):
    old_dir = ROOT / "Contant-Aware-DeepH-Data" / "Data" / "Coordinate"
    old = {p.name.replace(".jpgLM", ".jpg"): p for p in old_dir.glob("*.npy")}
    path = Path(args.output)
    with path.with_suffix(".tmp").open("w") as f:
        writer = None
        for group, video, paths in selected(args.split, args.per_video):
            for p in paths:
                for label, src in [("manual", old[p.name]), ("v2", p)]:
                    pts = np.array(
                        np.load(src, allow_pickle=True).item()["matche_pts"][:6],
                        dtype=float,
                    )
                    if pts.shape != (6, 2, 2):
                        raise ValueError(p)
                    row = dict(
                        group=group, video=video, pair=p.stem, label=label, **audit(pts)
                    )
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--per-video", type=int, default=0)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
