"""Measure the headroom of target refinement on the entire independent validation schedule."""
from hashlib import sha256
import json
from pathlib import Path
import socket
import time

import cv2
import numpy as np
import torch

from mega_pose import compute_pose_error, estimate_pose_cv2_ransac
from mega_uncertainty import central
from openloris_office import digest, freeze
from rsvi_pose_report import auc
from slim_refiner import Examples, PLAN, STORE, WARP, output_path


OUT = STORE / "validation-control-edge04"
ARMS = ("initial", "parent", "oracle_location", "oracle_mask", "oracle_mask_location")


def evaluate(i, ids, data):
    seed = 76701 + i
    item = data.pair(ids, seed, True)
    p, q, cameras, truth = (item[k] for k in ("p", "q", "K", "T"))
    known = item["known"].cpu().numpy()
    good = item["good"].cpu().numpy() if len(p) else known
    delta = np.zeros_like(q)
    if good.any():
        delta[good] = item["target"].cpu().numpy()[good]
    assert good.shape == known.shape == (len(p),) and np.all(~good | known)
    errors = dict.fromkeys(ARMS, None)
    coords_sha = sha256(p.tobytes() + q.tobytes()).hexdigest()
    if len(p) >= 7:
        order = np.random.RandomState(seed).permutation(len(p))
        cv2.setRNGSeed(seed)
        threshold = .5 / sum(np.abs(k[:2, :2]).mean() for k in cameras)
        try:
            init = estimate_pose_cv2_ransac(p[order], q[order], *cameras, threshold)
        except (cv2.error, AssertionError):
            init = None
        if init is not None:
            start = (init[0], init[1][:, 0])
            inverses = [np.linalg.inv(k[:2, :2]) for k in cameras]

            def error(pose):
                angle = float(max(compute_pose_error(truth[:3, :3], truth[:3, 3], *pose)))
                return angle if np.isfinite(angle) else None

            errors["initial"] = error(start)
            for arm in ARMS[1:]:
                mask = good if "mask" in arm else np.ones(len(p), dtype=bool)
                if mask.sum() < 7:
                    continue
                xy = q + delta if "location" in arm else q
                rays = [np.column_stack(((pts[mask] - k[:2, 2]) @ inv.T, np.ones(mask.sum())))
                        for pts, k, inv in zip((p, xy), cameras, inverses, strict=True)]
                unit = np.broadcast_to(np.eye(2), (len(rays[0]), 2, 2))
                errors[arm] = error(central(start, *rays, inverses, unit))
    return dict(i=i, ids=ids.tolist(), n=len(p), depth_valid=int(known.sum()),
                recoverable=int(good.sum()), coords_sha256=coords_sha, errors=errors)


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    pairs = np.load(PLAN / "validation.npy")
    plan = json.loads((PLAN / "summary.json").read_text())
    fingerprint = sha256(pairs.tobytes()).hexdigest()
    assert fingerprint == plan["validation_sha256"] and pairs.shape == (4400, 2)
    data = Examples()
    OUT.mkdir(exist_ok=True)
    freeze(OUT / "config.json", dict(validation_sha256=fingerprint, pairs=len(pairs), seed="76701 + pair index",
           images=digest(PLAN / "images.json"), budget=500, hostname=socket.gethostname(),
           torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), opencv=cv2.__version__,
           frontend=json.loads((data.parent.cache / "config.json").read_text()),
           source=digest(Path(__file__)), sample_source=digest(Path(Examples.pair.__wrapped__.__code__.co_filename)),
           warp=digest(Path(WARP.__code__.co_filename)), solver=digest(Path(central.__code__.co_filename)),
           init=digest(Path(estimate_pose_cv2_ransac.__code__.co_filename)),
           protocol="same raw five-point initialization, 0.5 px threshold and identity target covariance in every refit",
           oracle="recoverable targets pass the released two-depth warp and have initial residual <=5 resized pixels; "
                  "location replaces those targets with the depth projection, mask keeps only those matches",
           invalid="unavailable initialization or fewer than seven retained matches count at 90 degrees",
           usage="validation diagnostics with reference geometry, excluded from training and checkpoint selection"))
    pending = []
    for i, pair in enumerate(pairs):
        dest = OUT / f"{i:04d}.json"
        if dest.is_file():
            assert json.loads(dest.read_text())["ids"] == pair.tolist()
        else:
            pending.append(i)
    available = set()
    while pending:
        for idx in {int(v) for i in pending for v in pairs[i]} - available:
            image, depth = data.images[idx][:2]
            if output_path(image).is_file() and (STORE / "depth" / depth).is_file():
                available.add(idx)
        waiting = []
        for i in pending:
            if all(v in available for v in pairs[i]):
                freeze(OUT / f"{i:04d}.json", evaluate(i, pairs[i], data))
            else:
                waiting.append(i)
        print("validation controls", len(pairs) - len(waiting), "/", len(pairs), flush=True)
        if len(waiting) == len(pending):
            time.sleep(30)
        pending = waiting
    rows = [json.loads((OUT / f"{i:04d}.json").read_text()) for i in range(len(pairs))]
    scores = {}
    for arm in ARMS:
        outcomes = [row["errors"][arm] for row in rows]
        values = [e if e is not None else 90. for e in outcomes]
        scores[arm] = dict(failed=sum(e is None for e in outcomes),
                           auc=[float(100 * auc(values, k)) for k in (5, 10, 20)])
    freeze(OUT / "scores.json", dict(pairs=len(rows), scores=scores))


if __name__ == "__main__":
    main()
