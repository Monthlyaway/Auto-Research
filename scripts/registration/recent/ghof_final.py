"""Measure clean-to-challenging flow transfer at identical physical labels."""

import argparse
import csv
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from flow_baselines import predictor, project
from track_data import sensor_flow


def digest(x):
    return sha256(np.ascontiguousarray(x).tobytes()).digest()


def sources():
    clean = np.load("data/modern/camflow/GHOF-Cam.npy", allow_pickle=True)
    final = np.load("data/modern/ghof_final/GHOF_Final_20230705.npy", allow_pickle=True)
    assert (len(clean), len(final)) == (254, 276)
    labels = defaultdict(list)
    for i, r in enumerate(clean):
        labels[digest(r["gt_flow"])].append(i)
    pairs = {}
    for i, r in enumerate(final):
        ids = labels[digest(r["gt_flow"])]
        if len(ids) == 1:
            k = ids[0]
            if not np.array_equal(r["gt_flow"], clean[k]["gt_flow"]):
                raise ValueError("Hash collision")
            pairs[i] = k
    return clean, final, pairs


def score(pred, gt, clean):
    err = np.linalg.norm(pred - gt, axis=2)
    if not np.isfinite(err).all():
        raise ValueError("Nonfinite flow error")
    out = dict(
        epe=err.mean(),
        pck1=(err <= 1.0).mean(),
        pck5=(err <= 5.0).mean(),
        static_mask_epe="",
        valid_static_epe="",
        outside_mask_epe="",
    )
    if clean is not None:
        mask = clean["mask"].astype(bool)
        out.update(
            static_mask_epe=(err * mask).mean(),
            valid_static_epe=err[mask].mean() if mask.any() else "",
            outside_mask_epe=err[~mask].mean() if (~mask).any() else "",
        )
    return out


def run(args):
    clean, final, pairs = sources()
    print(
        "Unique common label bindings",
        len(pairs),
        "clean IDs",
        len(set(pairs.values())),
        flush=True,
    )
    net = predictor("sea_native", args.device) if args.model == "sea_native" else None
    path = Path(args.output)
    tmp = path.with_suffix(".partial.csv")
    with tmp.open("w") as f:
        writer = None
        for split, items in [("clean", clean), ("final", final)]:
            for i, r in enumerate(items[: args.limit]):
                k = i if split == "clean" else pairs.get(i)
                ref = clean[k] if k is not None else None
                h, w = r["gt_flow"].shape[:2]
                if net is not None:
                    x = [
                        torch.from_numpy(cv2.cvtColor(r[key], cv2.COLOR_BGR2RGB))
                        .permute(2, 0, 1)[None]
                        .to(args.device)
                        for key in ("img1", "img2")
                    ]
                    if args.device == "cuda":
                        torch.cuda.synchronize()
                    start = perf_counter()
                    field = net(*x)[0].permute(1, 2, 0).cpu().numpy()
                    ms = (perf_counter() - start) * 1000
                    start = perf_counter()
                    plane = project(field)
                    preds = [
                        ("dense", field, ms),
                        ("plane", plane, ms + (perf_counter() - start) * 1000),
                    ]
                else:
                    y, x = np.mgrid[:h, :w]
                    xy = np.column_stack([x.ravel(), y.ravel()])
                    gyro = sensor_flow(r["homo"].reshape(-1, 3, 3), xy, h).reshape(
                        h, w, 2
                    )
                    preds = [("sensor_gyro", gyro, 0.0)]
                for m, p, ms in preds:
                    row = dict(
                        split=split,
                        sample=i,
                        category=r["split"],
                        name=r["idx"],
                        clean_id=k if k is not None else "",
                        method=m,
                        device=args.device,
                        ms=ms,
                        **score(p, r["gt_flow"], ref),
                    )
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                if (i + 1) % 50 == 0:
                    f.flush()
                    print(split, i + 1, flush=True)
    tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument(
        "--model", choices=["sea_native", "sensor_gyro"], default="sea_native"
    )
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    with torch.inference_mode():
        run(args)
