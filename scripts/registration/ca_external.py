"""Exact-motion transfer on DAVIS validation imagery with independent foreground."""

import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import torch

from ca_distill import infer, teacher_targets
from ca_homogan import model_and_basis

W, H = 640, 360
CORNERS = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
GRID = (
    np.stack(np.meshgrid(np.arange(8, W, 16), np.arange(8, H, 16)), axis=-1)
    .reshape(-1, 2)
    .astype(np.float32)
)


def video_frames(archive):
    names = archive.namelist()
    listing = next(n for n in names if n.endswith("ImageSets/2017/val.txt"))
    root = listing.removesuffix("ImageSets/2017/val.txt")
    videos = archive.read(listing).decode().split()
    if len(videos) != 30:
        raise ValueError("Expected the 30 official validation sequences")
    for v in videos:
        prefix = root + "Annotations/480p/" + v + "/"
        masks = sorted(n for n in names if n.startswith(prefix) and n.endswith(".png"))
        for i in np.rint(np.linspace(0, len(masks) - 1, 10)).astype(int):
            name = masks[i]
            stem = Path(name).stem
            jpg = root + f"JPEGImages/480p/{v}/{stem}.jpg"
            data = cv2.imdecode(
                np.frombuffer(archive.read(jpg), dtype=np.uint8), cv2.IMREAD_COLOR
            )
            indexed = np.asarray(Image.open(io.BytesIO(archive.read(name))))
            if indexed.ndim != 2:
                raise ValueError(f"Expected indexed segmentation in {name}")
            im = cv2.resize(data, (W, H))
            mask = cv2.resize(
                (indexed != 0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST
            )
            yield v, stem, im, mask


def warp(im, Hmat, border=cv2.BORDER_REFLECT_101):
    return cv2.warpPerspective(im, Hmat, (W, H), borderMode=border)


def cases(video, stem, im, mask):
    seed = int.from_bytes(
        sha256(f"davis-bg-v1/{video}/{stem}".encode()).digest()[:8], "big"
    )
    rng = np.random.default_rng(seed)
    dest = CORNERS + rng.uniform(-8, 8, 2) + rng.uniform(-2, 2, (4, 2))
    h = cv2.getPerspectiveTransform(CORNERS, dest.astype(np.float32))
    length = rng.uniform(2, 12)
    theta = rng.uniform(0, 2 * np.pi)
    translation = np.eye(3)
    translation[:2, 2] = length * np.array([np.cos(theta), np.sin(theta)])
    hf = translation @ h
    q = cv2.perspectiveTransform(GRID[None], h)[0]
    dilated = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    x, y = GRID.T.astype(int)
    valid = (
        (dilated[y, x] == 0)
        & (q[:, 0] >= 3)
        & (q[:, 0] < W - 3)
        & (q[:, 1] >= 3)
        & (q[:, 1] < H - 3)
    )
    # Exclude pixels covered by the independently moved foreground in either
    # condition, keeping exactly the same scoring support for the paired controls.
    coverage = warp(dilated, hf, cv2.BORDER_CONSTANT)
    ix, iy = np.rint(np.clip(q, [0, 0], [W - 1, H - 1])).astype(int).T
    valid &= coverage[iy, ix] == 0
    xy = GRID[valid]
    flow = q[valid] - xy
    if len(xy) < 8:
        raise ValueError(f"Insufficient visible background in {video}/{stem}")
    aligned = warp(im, h)
    alpha = warp(mask.astype(np.float32), hf, cv2.BORDER_CONSTANT)[:, :, None]
    background = cv2.inpaint(im, mask, 3, cv2.INPAINT_TELEA)
    mixed = np.rint(alpha * warp(im, hf) + (1 - alpha) * warp(background, h)).astype(
        np.uint8
    )
    return (("same_motion", aligned), ("moving_foreground", mixed)), xy, flow


def tensors(im1, im2, shape):
    patches = []
    gray = []
    for im in [im1, im2]:
        norm = (
            (im - np.array([118.93, 113.97, 102.60])) / np.array([69.85, 68.81, 72.45])
        ).mean(axis=2)
        patches.append(cv2.resize(norm, tuple(reversed(shape))).astype(np.float32))
        gray.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    return torch.from_numpy(np.stack(patches)[None]).cuda(), torch.from_numpy(
        np.stack(gray)[None]
    )


def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    teacher, params, grid = model_and_basis()
    basis = grid.permute(2, 3, 1, 0).cpu().numpy()
    from model.net import gen_basis
    from model.utils import upsample2d_flow_as

    native = gen_basis(*params.crop_size).reshape(8, 2, *params.crop_size)
    native = (
        upsample2d_flow_as(native, torch.empty(1, 1, H, W), if_rate=True)
        .permute(2, 3, 1, 0)
        .cpu()
        .numpy()
    )
    student, _, _ = model_and_basis()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    student.load_state_dict(state["student"])
    output = Path(args.output)
    tmp = output.with_suffix(".tmp")
    with ZipFile(args.archive) as archive, tmp.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["video", "frame", "condition", "method", "error_px", "points"])
        for n, (v, stem, im, mask) in enumerate(video_frames(archive)):
            if args.limit and n >= args.limit:
                break
            variants, xy, target = cases(v, stem, im, mask)
            x, y = xy.astype(int).T
            D = basis[y, x]
            oracle = np.linalg.lstsq(D.reshape(-1, 8), target.flatten(), rcond=None)[0]
            for cond, im2 in variants:
                xp, gray = tensors(im, im2, params.crop_size)
                refined, base = teacher_targets(
                    teacher, xp, gray, basis, params.crop_size
                )
                learned = infer(student, xp)[0].flatten().cpu().numpy()
                baseline = base[0].cpu().numpy()
                for method, field in [
                    ("zero", np.zeros_like(target)),
                    ("basis_projection", D @ oracle),
                    ("stock", native[y, x] @ baseline),
                    ("saved_base", D @ baseline),
                    ("weighted_tracks", D @ refined[0].cpu().numpy()),
                    ("student", D @ learned),
                ]:
                    err = np.linalg.norm(field - target, axis=1).mean()
                    writer.writerow([v, stem, cond, method, err, len(xy)])
            if (n + 1) % 10 == 0:
                stream.flush()
                print(n + 1, v, flush=True)
    tmp.replace(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", default="data/davis/2017-480p.zip")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int)
    with torch.inference_mode():
        run(p.parse_args())
