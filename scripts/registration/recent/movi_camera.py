"""Measure camera-induced motion in MOVi-E with independent rendering signals."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from tfrecord.reader import example_loader

Y, X = np.mgrid[2:256:4, 2:256:4]
XY = np.column_stack((X.ravel(), Y.ravel()))
FIELDS = [
    "video",
    "depth",
    "forward_flow",
    "segmentations",
    "metadata/height",
    "metadata/width",
    "metadata/video_name",
    "metadata/num_frames",
    "metadata/depth_range",
    "metadata/forward_flow_range",
    "camera/focal_length",
    "camera/sensor_width",
    "camera/quaternions",
    "camera/positions",
    "instances/is_dynamic",
]


def image(seq, frame, key):
    encoded = np.frombuffer(bytes(seq[key][frame]), dtype=np.uint8)
    im = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    if im is None or im.shape[:2] != (256, 256):
        raise ValueError((key, frame))
    return im


def decode(x, bounds):
    lo, hi = bounds
    return lo + x.astype(np.float64) * ((hi - lo) / 65535.0)


def camera(seq):
    focal = 256 * seq["camera/focal_length"].item() / seq["camera/sensor_width"].item()
    quat = seq["camera/quaternions"].reshape(24, 4)
    rot = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
    pos = seq["camera/positions"].reshape(24, 3)
    # Blender camera basis is right, up, back. Range is distance to optical center.
    rays = np.column_stack(
        ((XY[:, 0] - 127.5) / focal, -(XY[:, 1] - 127.5) / focal, -np.ones(len(XY)))
    )
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return focal, rot, pos, rays


def example(seq):
    if not all(
        seq["metadata/" + k].item() == v
        for k, v in [("width", 256), ("height", 256), ("num_frames", 24)]
    ):
        raise ValueError("Unexpected MOVi-E shape")
    focal, rot, pos, rays = camera(seq)
    rendered = seq["forward_flow"].reshape(24, 256, 256, 2)
    object_dynamic = np.r_[False, seq["instances/is_dynamic"].astype(bool)]
    for i in range(0, 24, 2):
        j = i + 1
        radius = decode(
            image(seq, i, "depth")[Y, X].ravel(), seq["metadata/depth_range"]
        )
        xyz = (rays * radius[:, None]) @ rot[i].T + pos[i]
        dst = (xyz - pos[j]) @ rot[j]
        uv = dst[:, :2] / (-dst[:, 2:]) * [focal, -focal] + 127.5
        truth = uv - XY
        valid = (dst[:, 2] < 0) & ((uv >= 0) & (uv <= 255)).all(1)
        motion = decode(
            rendered[i, Y, X].reshape(-1, 2)[:, ::-1],
            seq["metadata/forward_flow_range"],
        )
        seg = image(seq, i, "segmentations")[Y, X].ravel()
        if seg.max() >= len(object_dynamic):
            raise ValueError((seg.max(), len(object_dynamic)))
        yield i, j, truth, valid, motion, object_dynamic[seg], seg == 0, seg


def metrics(field, truth, valid, moving, bg):
    err = np.linalg.norm(field - truth, axis=1)
    groups = dict(
        all=valid, moving=valid & moving, static=valid & ~moving, background=valid & bg
    )
    row = {}
    for group, mask in groups.items():
        row[group + "_points"] = mask.sum()
        row[group + "_epe"] = err[mask].mean() if mask.any() else ""
    return row


def rows(path, model, device, limit):
    for scene in example_loader(str(path), None, description=FIELDS):
        for i, j, truth, valid, motion, moving, bg, seg in example(scene):
            fields = [("rendered_flow", motion), ("zero", np.zeros_like(truth))]
            if model is not None:
                from selection_dev import estimates

                imgs = [image(scene, k, "video") for k in (i, j)]
                dense, plane, _ = estimates(model, imgs, XY, device)
                fields.extend([("sea_native", dense), ("sea_native_plane", plane)])
                # Two different permissions: semantic motion labels vs exact errors.
                fields.append(
                    ("moving_mask_oracle", np.where(moving[:, None], plane, dense))
                )
                ed, ep = [np.linalg.norm(v - truth, axis=1) for v in (dense, plane)]
                fields.append(
                    ("point_oracle", np.where((ep < ed)[:, None], plane, dense))
                )
                region = dense.copy()
                for obj in np.unique(seg[valid]):
                    pixels = seg == obj
                    m = valid & pixels
                    if ep[m].mean() < ed[m].mean():
                        region[pixels] = plane[pixels]
                fields.append(("instance_oracle", region))
            for method, field in fields:
                yield dict(
                    scene=scene["metadata/video_name"].decode(),
                    frame=i,
                    target=j,
                    method=method,
                    **metrics(field, truth, valid, moving, bg),
                )
        if limit:
            return


def run(args):
    root = args.data
    shards = sorted(root.glob("movi_e-validation.tfrecord-*-of-00064"))
    if not shards or (not args.smoke and len(shards) != 64):
        raise ValueError(("MOVi-E validation shards", len(shards)))
    args.output.mkdir(parents=True, exist_ok=True)
    if args.model == "sea_native":
        from flow_baselines import predictor

        model = predictor("sea_uncertainty", args.device)
    else:
        model = None
    for p in shards[:1] if args.smoke else shards:
        dest = args.output / (p.name + ".csv")
        if not dest.is_file():
            tmp = dest.with_suffix(".partial.csv")
            with tmp.open("w") as f:
                writer = None
                for r in rows(p, model, args.device, args.smoke):
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=r)
                        writer.writeheader()
                    writer.writerow(r)
            tmp.replace(dest)
        print(p.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/movi_e/256x256/1.0.0"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", choices=["labels", "sea_native"], required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    if args.model == "labels":
        run(args)
    else:
        import torch

        torch.set_num_threads(3)
        with torch.inference_mode():
            run(args)
