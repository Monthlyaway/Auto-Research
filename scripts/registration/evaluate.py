"""Evaluate fixed correspondence fits and pixel-level interventions, including failures."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import poselib

from common import corner_error, read_image, scenes
from order import select_order
from ncc import direct_ncc
from refine import direct_ecc, patch_update

THRESHOLDS = (0.5, 1., 1.5, 2., 2.5, 3.)


def robust(pts0, pts1, threshold):
    if len(pts0) < 4:
        return None
    H, info = poselib.estimate_homography(pts0, pts1, {"max_reproj_error": threshold, "seed": 0})
    if info["num_inliers"] < 4 or abs(H[2, 2]) < 1e-10 or not np.isfinite(H).all():
        return None
    return H / H[2, 2]


def main(args):
    cv2.setNumThreads(1)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(".partial.csv")
    if args.threshold is None and args.split != "dev":
        raise ValueError("Supply the threshold selected on development for test evaluation")
    columns = ["scene", "frame", "matcher", "device", "method", "threshold", "matches",
               "corner_px", "ms", "front_ms"]
    with temp.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for scene in scenes(args.split):
            im0, S0 = read_image(scene, 1)
            for frame in range(2, 7):
                im1, S1 = read_image(scene, frame)
                truth = S1 @ np.loadtxt(scene / f"H_1_{frame}") @ np.linalg.inv(S0)
                matches = Path("outputs/matches") / args.matcher / args.device / scene.name / f"{frame}.npz"
                with np.load(matches) as cache:
                    pts0, pts1 = cache["pts0"], cache["pts1"]
                    front = cache["front_ms"].item()
                thresholds = [args.threshold] if args.threshold else THRESHOLDS
                for threshold in thresholds:
                    start = perf_counter()
                    base = robust(pts0, pts1, threshold)
                    base_ms = (perf_counter() - start) * 1000
                    for name in args.methods:
                        start = perf_counter()
                        model = base
                        if base is not None and name == "ecc":
                            model = direct_ecc(im0, im1, base)
                        if base is not None and name == "patch":
                            model = patch_update(im0, im1, base)
                        if base is not None and name in ("ncc", "joint"):
                            model = direct_ncc(im0, im1, base, pts0, pts1, prior=name == "joint")
                        if base is not None and name in ("order", "order_no_id", "order_joint"):
                            model = select_order(pts0, pts1, base, im0.shape, identity=name != "order_no_id")
                            if name == "order_joint" and model is base:
                                model = direct_ncc(im0, im1, base, pts0, pts1, prior=True)
                        ms = base_ms + (perf_counter() - start) * 1000
                        writer.writerow(dict(scene=scene.name, frame=frame, matcher=args.matcher,
                                             device=args.device, method=name, threshold=threshold,
                                             matches=len(pts0), corner_px=corner_error(model, truth, im0.shape),
                                             ms=round(ms, 4), front_ms=round(front, 4)))
            f.flush()
    temp.replace(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--matcher", choices=["lightglue", "xfeat", "loma_b", "romav2_precise", "loma_b_native", "romav2_precise_native"], required=True)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--threshold", type=float)
    p.add_argument("--methods", nargs="+", choices=["base", "ecc", "patch", "ncc", "joint", "order", "order_no_id", "order_joint"], default=["base"])
    p.add_argument("--output", required=True)
    main(p.parse_args())
