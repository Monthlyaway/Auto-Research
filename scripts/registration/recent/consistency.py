"""Evaluate a deployable symmetric flow and image-guided residual on released motion fields."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from camera import batch, load, point_errors
from ca_data import frames, selected


def grid_for(field):
    h, w = field.shape[:2]
    y, x = torch.meshgrid(
        torch.arange(h, device=field.device),
        torch.arange(w, device=field.device),
        indexing="ij",
    )
    return torch.stack((x, y), dim=-1).float()


def inverse(other, initial, grid):
    """Solve u = -b(x+u) in the source frame. Keep the direct field outside the overlap."""
    h, w = other.shape[:2]
    norm = other.new_tensor([2 / (w - 1), 2 / (h - 1)])
    u = initial
    for _ in range(3):
        xy = grid + u
        u = -F.grid_sample(
            other.permute(2, 0, 1)[None],
            (xy * norm - 1)[None],
            align_corners=True,
            padding_mode="border",
        )[0].permute(1, 2, 0)
    xy = grid + u
    valid = ((xy >= 0) & (xy <= other.new_tensor([w - 1, h - 1]))).all(
        dim=-1, keepdim=True
    )
    return torch.where(valid, u, initial)


def tangent(coords, shape):
    """Eight first-order projective displacement modes in centered coordinates."""
    h, w = shape
    x = (coords[..., 0] - (w - 1) / 2) / (w / 2)
    y = (coords[..., 1] - (h - 1) / 2) / (w / 2)
    z, one = np.zeros_like(x), np.ones_like(x)
    return np.stack(
        (
            np.stack((one, x, y, z, z, z, x * x, x * y), -1),
            np.stack((z, z, z, one, x, y, x * y, y * y), -1),
        ),
        -2,
    )


def track_measurements(ref, target, field):
    src = cv2.goodFeaturesToTrack(ref, 2000, 0.002, 6)
    if src is None:
        return (
            np.empty((0, 2), np.float32),
            np.empty((0, 2), np.float32),
            np.empty(0, np.float32),
            np.empty(0, np.float32),
        )
    x, y = src[:, 0].astype(int).T
    d = field[y, x]
    dest = np.ascontiguousarray(src + d[:, None, :], dtype=np.float32)
    opts = dict(
        winSize=(17, 17),
        maxLevel=1,
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 25, 0.005),
    )
    end, good, err = cv2.calcOpticalFlowPyrLK(ref, target, src, dest, **opts)
    back, good2, _ = cv2.calcOpticalFlowPyrLK(target, ref, end, src.copy(), **opts)
    cycle = np.linalg.norm(src[:, 0] - back[:, 0], axis=1)
    keep = (good[:, 0] != 0) & (good2[:, 0] != 0) & (err[:, 0] < 22) & (cycle < 0.35)
    return src[keep, 0], (end[:, 0] - src[:, 0] - d)[keep], cycle[keep], err[keep, 0]


def correction(ref, target, field, mask, full_basis):
    src, delta, _, _ = track_measurements(ref, target, field)
    if len(src) < 12:
        return field
    x, y = src.astype(int).T
    B = full_basis[y, x].astype(np.float64)
    G = full_basis[12::24, 12::24].reshape(-1, 2, 8).astype(np.float64)
    prior = 0.05 * np.einsum("nki,nkj->ij", G, G) / len(G)
    # Average tied confidences, including the constant-mask case.
    from scipy.stats import rankdata

    ranks = (rankdata(mask[y, x]) - 1) / (len(B) - 1)
    weights = (0.1 + ranks**2) / (0.1 + 1 / 3)
    w = np.zeros(8)
    for _ in range(8):
        residual = B @ w - delta
        rw = weights * (1 + (residual**2).sum(axis=1) / 0.75**2) ** -2 / len(B)
        lhs = np.einsum("n,nki,nkj->ij", rw, B, B) + prior
        rhs = np.einsum("n,nki,nk->i", rw, B, residual) + prior @ w
        step = -np.linalg.lstsq(lhs, rhs, rcond=1e-8)[0]
        w += step
        if np.max(np.abs(step)) < 0.001:
            break
    return field + full_basis @ w.astype(np.float32)


def predictions(net, params, imgs, name, basis, grid):
    torch.cuda.synchronize()
    start = perf_counter()
    out = net(batch(imgs, params.crop_size, name))
    torch.cuda.synchronize()
    ms = (perf_counter() - start) * 1000
    f, b = [out[k][0] for k in ("flow_f", "flow_b")]
    yield "released", out, ms
    start = perf_counter()
    fi, bi = inverse(b, f, grid), inverse(f, b, grid)
    sym = ((f + fi) / 2, (b + bi) / 2)
    torch.cuda.synchronize()
    sym_ms = ms + (perf_counter() - start) * 1000

    def fields(t):
        return dict(flow_f=t[0][None], flow_b=t[1][None])

    yield "inverse", fields((fi, bi)), sym_ms
    yield "symmetric", fields(sym), sym_ms
    gray = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in imgs]
    for label, pair, prior_ms in [
        ("tracks", (f, b), ms),
        ("symmetric_tracks", sym, sym_ms),
    ]:
        start = perf_counter()
        fixed = []
        for i, key in enumerate(("mask_f", "mask_b")):
            mask = out[key][0, 0].detach().cpu().numpy()
            if mask.shape != gray[i].shape:
                mask = cv2.resize(mask, gray[i].shape[::-1])
            corrected = correction(
                gray[i], gray[1 - i], pair[i].cpu().numpy(), mask, basis
            )
            fixed.append(torch.from_numpy(corrected))
        yield label, fields(fixed), prior_ms + (perf_counter() - start) * 1000


def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    model, params = load(args.model)
    grid = grid_for(torch.empty(360, 640, 2, device="cuda"))
    basis = tangent(grid.cpu().numpy(), (360, 640))
    path = Path(args.output)
    temp = path.with_suffix(".partial.csv")
    with temp.open("w") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "group",
                "video",
                "pair",
                "method",
                "error_px",
                "min_direction_px",
                "ms",
            ],
        )
        writer.writeheader()
        count = 0
        for group, video, paths in selected(
            args.split, 30 if args.split == "dev" else 0
        ):
            labels = [np.load(p, allow_pickle=True).item() for p in paths]
            folder = frames(video, {a[k] for a in labels for k in ("path1", "path2")})
            for p, ann in zip(paths, labels):
                imgs = [
                    cv2.resize(cv2.imread(str(folder / ann[k])), (640, 360))
                    for k in ("path1", "path2")
                ]
                points = np.asarray(ann["matche_pts"][:6])
                for mode, out, ms in predictions(
                    model, params, imgs, args.model, basis, grid
                ):
                    err, minimum = point_errors(args.model, points, out)
                    writer.writerow(
                        dict(
                            group=group,
                            video=video,
                            pair=p.stem,
                            method=mode,
                            error_px=err,
                            min_direction_px=minimum,
                            ms=ms,
                        )
                    )
                count += 1
                if args.limit and count >= args.limit:
                    break
            stream.flush()
            print(video, count, flush=True)
            if args.limit and count >= args.limit:
                break
    temp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["camflow", "dmhomo"], required=True)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int)
    with torch.inference_mode():
        run(p.parse_args())
