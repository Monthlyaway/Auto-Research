"""Compare local six-DoF pose refinement with the current EPnP initialization."""

import argparse
from pathlib import Path
import csv
import json

import cv2
import numpy as np
from tfrecord.reader import example_loader

from movi_camera import FIELDS, XY, X, Y, camera, decode, example, image, metrics


def refine(xyz, flow, camera_matrix, keep, pixels):
    """Cauchy IRLS on image residuals with left-multiplied SE(3) increments."""
    R, t = np.eye(3), np.zeros(3)
    target_uv = pixels + flow
    focal = np.diag(camera_matrix)[:2]
    center = camera_matrix[:2, 2]
    for _ in range(5):
        target = xyz @ R.T + t
        use = keep & (target[:, 2] > 1e-6)
        if use.sum() < 6:
            break
        pts = target[use]
        normalized = pts[:, :2] / pts[:, 2:]
        a, b = normalized.T
        inv_z = 1 / pts[:, 2]
        diff = target_uv[use] - (normalized * focal + center)
        jac = np.zeros((len(pts), 2, 6))
        jac[:, 0, :] = (
            np.stack(
                (-a * b, 1 + a * a, -b, inv_z, np.zeros_like(a), -a * inv_z), axis=1
            )
            * focal[0]
        )
        jac[:, 1, :] = (
            np.stack(
                (-1 - b * b, a * b, a, np.zeros_like(a), inv_z, -b * inv_z), axis=1
            )
            * focal[1]
        )
        sqrt_w = (1 + (diff * diff).sum(1) / 1.5**2) ** -0.5
        A = (jac * sqrt_w[:, None, None]).reshape(-1, 6)
        B = (diff * sqrt_w[:, None]).ravel()
        step, _, rank, _ = np.linalg.lstsq(A, B, rcond=1e-8)
        if rank < 6:
            break
        dR = cv2.Rodrigues(step[:3])[0]
        R, t = dR @ R, dR @ t + step[3:]
    transformed = xyz @ R.T + t
    # Record invalid projections with the same convention used for the EPnP control.
    return (
        transformed[:, :2] / transformed[:, 2:].clip(min=1e-8) * focal + center - pixels
    )


def movi(args):
    manifest = json.loads((args.data / "validation-manifest.json").read_text())
    if len(manifest) != 64:
        raise ValueError("Incomplete validation")
    for item in manifest[:1] if args.smoke else manifest:
        shard = args.data / Path(item["name"]).name
        dest = args.output / (shard.name + ".csv")
        if dest.exists():
            continue
        tmp = dest.with_suffix(".partial.csv")
        with tmp.open("w") as f:
            writer = None
            for record in example_loader(str(shard), None, description=FIELDS):
                scene = record["metadata/video_name"].decode()
                focal, _, _, rays = camera(record)
                matrix = np.array([[focal, 0, 127.5], [0, focal, 127.5], [0, 0, 1.0]])
                with np.load(args.cache / (scene + ".npz")) as cache:
                    dense = cache["dense"].transpose(0, 2, 3, 1).reshape(12, -1, 2)
                for n, (i, j, truth, valid, _, moving, bg, _) in enumerate(
                    example(record)
                ):
                    radius = decode(
                        image(record, i, "depth")[Y, X].ravel(),
                        record["metadata/depth_range"],
                    )
                    xyz = rays * radius[:, None] * [1, -1, -1]
                    good = np.isfinite(xyz).all(1) & (xyz[:, 2] > 0)
                    for name, mask in [
                        ("depth_local", good),
                        ("depth_local_bg", good & bg),
                    ]:
                        pred = refine(xyz, dense[n], matrix, mask, XY)
                        row = dict(
                            scene=scene,
                            frame=i,
                            target=j,
                            method=name,
                            **metrics(pred, truth, valid, moving, bg),
                        )
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=row.keys())
                            writer.writeheader()
                        writer.writerow(row)
                    if args.smoke:
                        break
                if args.smoke:
                    break
            if writer is None:
                raise ValueError(shard)
        tmp.replace(dest)
        print(shard.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/movi_e/256x256/1.0.0"))
    p.add_argument(
        "--cache", type=Path, default=Path("outputs/movi-learn-cache-v1/validation")
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    movi(args)
