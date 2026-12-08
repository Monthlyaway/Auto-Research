"""Audit Sintel camera targets against the released optical flow on identical pixels."""

import argparse
from pathlib import Path
import struct

import cv2
import numpy as np

from confirmation import write_rows

SHAPE = (436, 1024)
Y, X = np.mgrid[4:436:8, 4:1024:8]
XY = np.column_stack((X.ravel(), Y.ravel()))
HOM = np.column_stack((XY, np.ones(len(XY))))


def field_file(path, channels):
    with path.open("rb") as f:
        magic, width, height = struct.unpack("<4sii", f.read(12))
        if magic != b"PIEH" or (height, width) != SHAPE:
            raise ValueError(path)
        return np.fromfile(f, dtype="<f4").reshape(*SHAPE, channels)


def camera(path):
    with path.open("rb") as f:
        if f.read(4) != b"PIEH":
            raise ValueError(path)
        data = np.fromfile(f, dtype="<f8")
    if len(data) != 21 or not np.isfinite(data).all():
        raise ValueError(path)
    pose = np.eye(4)
    pose[:3] = data[9:].reshape(3, 4)
    return data[:9].reshape(3, 3), pose


def render(depth, ks, kt, transform, radial=False):
    rays = HOM @ np.linalg.inv(ks).T
    if radial:
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    src = rays * depth[:, None]
    moved = src @ transform[:3, :3].T + transform[:3, 3]
    projected = moved @ kt.T
    uv = np.divide(
        projected[:, :2],
        projected[:, 2:],
        out=np.full((len(depth), 2), np.nan),
        where=projected[:, 2:] > 0,
    )
    return uv - XY


def paired_frames(root):
    folder = root / "flow/training/flow"
    seqs = sorted(p for p in folder.iterdir() if p.is_dir())
    if len(seqs) != 23:
        raise ValueError(("Unexpected optical-flow scene count", len(seqs)))
    for seq in seqs:
        frames = sorted(seq.glob("frame_*.flo"))
        if not frames or [int(p.stem[6:]) for p in frames] != list(
            range(1, len(frames) + 1)
        ):
            raise ValueError(seq)
        yield seq.name, frames


def labels(root, path):
    seq, name = path.parent.name, path.stem
    nxt = f"frame_{int(name[6:]) + 1:04d}"
    training = root / "geometry/training"
    depth = (
        field_file(training / "depth" / seq / (name + ".dpt"), 1)[Y, X, 0]
        .ravel()
        .astype(float)
    )
    ks, es = camera(training / "camdata_left" / seq / (name + ".cam"))
    kt, et = camera(training / "camdata_left" / seq / (nxt + ".cam"))
    transform = et @ np.linalg.inv(es)
    flow = field_file(path, 2)[Y, X].reshape(-1, 2)
    invalid = cv2.imread(
        str(root / "flow/training/invalid" / seq / (name + ".png")),
        cv2.IMREAD_GRAYSCALE,
    )
    if invalid is None or invalid.shape != SHAPE:
        raise ValueError((seq, name, "invalid"))
    mask = (
        (invalid[Y, X].ravel() == 0)
        & np.isfinite(flow).all(1)
        & np.isfinite(depth)
        & (depth > 0)
    )
    return depth, ks, kt, transform, flow, mask, nxt


def support(camera_flow, mask):
    uv = camera_flow + XY
    return (
        mask
        & np.isfinite(uv).all(1)
        & (uv >= 0).all(1)
        & (uv[:, 0] <= SHAPE[1] - 1)
        & (uv[:, 1] <= SHAPE[0] - 1)
    )


def audit(root, name, frames, smoke):
    for path in frames[:1] if smoke else frames:
        depth, ks, kt, tf, flow, mask, _ = labels(root, path)
        candidates = {
            "z": render(depth, ks, kt, tf),
            "range": render(depth, ks, kt, tf, True),
            "reversed": render(depth, ks, kt, np.linalg.inv(tf)),
        }
        valid = np.logical_and.reduce([support(v, mask) for v in candidates.values()])
        if valid.sum() < 12:
            raise ValueError((name, path))
        for label, field in candidates.items():
            err = np.linalg.norm(field - flow, axis=1)[valid]
            yield dict(
                sequence=name,
                frame=path.stem,
                convention=label,
                points=valid.sum(),
                median=float(np.median(err)),
                p25=float(np.quantile(err, 0.25)),
                within_0p1=(err < 0.1).mean(),
                within_1=(err < 1.0).mean(),
                median_flow=np.median(np.linalg.norm(flow[valid], axis=1)),
                median_camera=np.median(np.linalg.norm(field[valid], axis=1)),
                translation=np.linalg.norm(tf[:3, 3]),
                rotation_deg=np.degrees(
                    np.arccos(np.clip((np.trace(tf[:3, :3]) - 1) / 2, -1, 1))
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/sintel"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    for seq, files in paired_frames(a.data):
        dst = a.output / (seq + ".csv")
        if not dst.exists():
            write_rows(dst, audit(a.data, seq, files, a.smoke))
        print(seq, flush=True)
        if a.smoke:
            break
