"""Audit label geometry and shared-frame dependencies on the complete GHOF-Cam release."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np


def audit(path):
    dataset = np.load(path, allow_pickle=True)
    parent = list(range(len(dataset)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    refs = {}
    data = []
    for i, r in enumerate(dataset):
        for k in ("img1", "img2"):
            digest = sha256(r[k].tobytes()).digest()
            if digest in refs:
                parent[root(i)] = root(refs[digest])
            refs[digest] = i
        gt = r["gt_flow"]
        mask = r["mask"].astype(bool)
        h, w = mask.shape
        y, x = np.mgrid[4:h:8, 4:w:8]
        valid = mask[y, x]
        a = np.stack((x[valid], y[valid]), -1).astype(np.float64)
        b = a + gt[y[valid], x[valid]]
        H, _ = cv2.findHomography(a, b, method=0)
        if H is None:
            raise ValueError(i)
        y, x = np.mgrid[:h, :w].astype(np.float32)
        xy = np.stack((x, y), -1)
        plane = cv2.perspectiveTransform(xy, H) - xy
        discrepancy = np.linalg.norm(gt - r["homo_field"], axis=-1)
        residual = np.linalg.norm(gt - plane, axis=-1)
        data.append(
            dict(
                sample=i,
                category=r["split"],
                name=r["idx"],
                homo_vs_flow_epe=(discrepancy * mask).mean(),
                fitted_label_plane_epe=(residual * mask).mean(),
                valid_fraction=mask.mean(),
                component=None,
            )
        )
    for i, row in enumerate(data):
        row["component"] = root(i)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", default="data/modern/camflow/GHOF-Cam.npy")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cv2.setNumThreads(1)
    rows = audit(args.archive)
    with args.output.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for g in sorted(set(r["category"] for r in rows)):
        subset = [r for r in rows if r["category"] == g]
        print(
            g,
            len(subset),
            len(set(r["component"] for r in subset)),
            *[
                np.mean([r[k] for r in subset])
                for k in ["homo_vs_flow_epe", "fitted_label_plane_epe"]
            ],
        )
