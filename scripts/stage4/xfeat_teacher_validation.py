"""Estimate recoverable pose accuracy at frozen XFeat* sources on independent validation scenes."""
from hashlib import sha256
import json
from pathlib import Path
import socket
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from mega_pose import compute_pose_error, estimate_pose_cv2_ransac
from mega_uncertainty import central
from openloris_office import digest, freeze
from rsvi_pose_report import auc
from rsvi_romav2 import RoMaV2
from slim_plan import STORE, PLAN, save_json
from slim_refiner import read_view, WARP, output_path
from train_uncertainty import predict_covariance
from xfeat_local import Frontend, LocalRefiner

OUT = STORE/"validation-xfeat-dense-targets-5090"
SNAPSHOT = STORE/"validation-first-snapshots-edge04/xfeat.pt"
ARMS = ("initial","uniform","student","fast_sparse_local","fast_sparse","gt_sparse_local","fast_native")
TOL = 8


def finite_error(pose, truth):
    if pose is None:
        return None
    err = max(compute_pose_error(truth[:3, :3], truth[:3, 3], *pose))
    return float(err) if np.isfinite(err) else None


def initialize(p, q, ks, seed):
    if len(p) < 7:
        return None
    order = np.random.RandomState(seed).permutation(len(p))
    cv2.setRNGSeed(seed)
    threshold = .5/sum(np.abs(k[:2, :2]).mean() for k in ks)
    try:
        init = estimate_pose_cv2_ransac(p[order], q[order], *ks, threshold)
    except (AssertionError, cv2.error):
        init = None
    return (init[0], init[1][:, 0]) if init is not None else None


def solve(start, p, q, ks, cov):
    if start is None:
        return None
    inv = [np.linalg.inv(k[:2, :2]) for k in ks]
    rays = [np.column_stack(((xy-k[:2, 2])@ki.T, np.ones(len(xy))))
            for xy, k, ki in zip((p, q), ks, inv, strict=True)]
    return central(start, *rays, inv, cov)


def covariances(precision):
    eigen, vec = np.linalg.eigh(precision.astype(float))
    return (vec*(1/eigen.clip(1.e-6))[:,None,:]) @ vec.transpose(0,2,1)


@torch.inference_mode()
def compare(i, ids, images, frontend, net, dense):
    seed = 76701+i
    torch.manual_seed(seed)
    a, b = [read_view(images[idx], True) for idx in ids]
    m = frontend.match((a[0], b[0]), (a[1], b[1]), seed)
    p, q = m.p.cpu().numpy(), m.q.cpu().numpy()
    ks = [np.diag([1/v[2][0], 1/v[2][1], 1.])@v[3] for v in (a, b)]
    truth = b[4] @ np.linalg.inv(a[4])
    field = dense.match(*(cv2.cvtColor(v[0], cv2.COLOR_GRAY2RGB) for v in (a, b)))
    start = initialize(p, q, ks, seed)
    errors = dict.fromkeys(ARMS, None)
    errors["initial"] = finite_error(start, truth)
    counts = dict(n_sparse=len(p), known=0, gt_local=0, fast_valid=0, fast_local=0, n_dense=0)
    if len(p):
        delta, cov = predict_covariance(net(m))
        unit = np.broadcast_to(np.eye(2), (len(q), 2, 2))
        def tensor(x):
            return torch.as_tensor(x, device=m.p.device, dtype=torch.float32)[None]
        known, gt = WARP(m.p[None]*tensor(a[2]), a[5], b[5], tensor(truth), tensor(a[3]), tensor(b[3]))
        target = gt[0]/tensor(b[2])[0]
        local = known[0] & target.isfinite().all(-1) & ((target-m.q).norm(dim=-1) <= TOL)
        grid = ((m.p+.5)*(2/1024)-1)[None, :, None]
        def sample(values):
            feat = values.reshape(1, *values.shape[1:3], -1).permute(0,3,1,2).float()
            return F.grid_sample(feat, grid, align_corners=False)[0, :, :, 0].T
        alternative = (sample(field["warp_AB"])+1)*512-.5
        confidence = sample(field["overlap_AB"]).flatten()
        valid = (confidence >= .5) & ((alternative >= 0) & (alternative < tensor(b[1])[0])).all(1)
        near = valid & ((alternative-m.q).norm(dim=-1) <= TOL)
        counts.update(known=int(known.sum()), gt_local=int(local.sum()), fast_valid=int(valid.sum()), fast_local=int(near.sum()))
        variants = {"uniform":(q, unit), "student":(q+delta.cpu().numpy(), cov.cpu().numpy().astype(float)),
                    "fast_sparse_local":(torch.where(near[:,None], alternative, m.q).cpu().numpy(), unit),
                    "fast_sparse":(torch.where(valid[:,None], alternative, m.q).cpu().numpy(), unit),
                    "gt_sparse_local":(torch.where(local[:,None], target, m.q).cpu().numpy(), unit)}
        for arm, (revised, weight) in variants.items():
            errors[arm] = finite_error(solve(start, p, revised, ks, weight), truth)
    # Same intensity information, bottom/right padding, capped budget and final solver.
    # Dense native refers to where the source points came from, not a color-image benchmark preset.
    xy, _, pa, pb = dense.sample(field, 5000)
    x, y = dense.to_pixel_coordinates(xy, 1024, 1024, 1024, 1024)
    x, y = (x-.5).cpu().numpy(), (y-.5).cpu().numpy()
    valid = np.ones(len(x), dtype=bool)
    for pts, v in zip((x, y), (a, b), strict=True):
        valid &= ((pts >= 0) & (pts < v[1])).all(1)
    ii = np.flatnonzero(valid)
    if len(ii) > 500:
        ii = np.sort(np.random.default_rng(seed+557).choice(ii, 500, replace=False))
    x, y = x[ii], y[ii]
    w = covariances(torch.stack((pa[ii], pb[ii]), 1).cpu().numpy())
    errors["fast_native"] = finite_error(solve(initialize(x, y, ks, seed), x, y, ks, w), truth)
    counts["n_dense"] = len(x)
    return dict(ids=ids.tolist(), errors=errors, **counts)


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    torch.set_float32_matmul_precision("highest")
    pairs = np.load(PLAN/"validation.npy")
    assert len(pairs) == 4400
    images = json.loads((PLAN/"images.json").read_text())
    ckpt = torch.load(SNAPSHOT, weights_only=False, map_location="cpu")
    assert ckpt["config"]["validation"] == sha256(pairs.tobytes()).hexdigest()
    student = LocalRefiner().cuda().eval()
    student.load_state_dict(ckpt["model"])
    frontend = Frontend()
    dense = RoMaV2(RoMaV2.Cfg(setting="fast")).eval()
    freeze(OUT/"config.json", dict(source=digest(Path(__file__)), snapshot=digest(SNAPSHOT), steps=ckpt["progress"][2],
           validation=ckpt["config"]["validation"], fast=digest(Path("checkpoints/modern/hub/checkpoints/romav2.0.1.pt")),
           solver=digest(Path(central.__code__.co_filename)), init="raw uncorrected 500-budget OpenCV 0.5 px",
           geometry="all matchers see the same 1024 padded grayscale images; coordinates centered on integer pixels",
           protocol="student adds coordinates and covariance; Fast target substitution and GT oracle use uniform weights",
           policy="bilinear forward warp at sparse source, overlap >=.5 and inside real target. Local arm also requires displacement <=8px",
           truth="in the GT local arm only, use official two-depth warp if consistent and within 8px",
           selection="diagnostic on full independent validation; same step-500 frozen head on all pairs",
           gpu=torch.cuda.get_device_name(), host=socket.gethostname(), torch=str(torch.__version__)))
    available = set()
    pending = [i for i in range(len(pairs)) if not (OUT/f"{i:04d}.json").exists()]
    while pending:
        for idx in {v for i in pending for v in pairs[i]} - available:
            image, dep = images[idx][:2]
            if output_path(image).exists() and (STORE/"depth"/dep).exists():
                available.add(idx)
        left = []
        for i in pending:
            if all(v in available for v in pairs[i]):
                save_json(OUT/f"{i:04d}.json", compare(i, pairs[i], images, frontend, student, dense))
            else:
                left.append(i)
        if len(left) == len(pending):
            time.sleep(30)
        pending = left
        print("completed", len(pairs)-len(pending), "/", len(pairs), flush=True)
    rows = [json.loads((OUT/f"{i:04d}.json").read_text()) for i in range(len(pairs))]
    scores = {}
    for arm in ARMS:
        err = [r["errors"][arm] for r in rows]
        scores[arm] = dict(failures=sum(v is None for v in err),
                           auc=[float(100*auc([90. if v is None else v for v in err], k)) for k in (5,10,20)])
    save_json(OUT/"scores.json", dict(pairs=len(rows), scores=scores))
    print(scores, flush=True)


if __name__ == "__main__":
    main()
