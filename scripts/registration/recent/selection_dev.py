"""Measure and predict dense/plane choice using SEA-RAFT's released log-scale map."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch

from flow_baselines import predictor, project
from ca_data import frames, selected
from tum import SPLITS, X, Y, evaluation_pairs


def estimates(net, images, points, device):
    x, y = points.astype(int).T
    inputs = [
        torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        .permute(2, 0, 1)[None]
        .to(device)
        for im in images
    ]
    f, uncertainty = net(*inputs)
    f = f[0].permute(1, 2, 0).cpu().numpy()
    h = project(f)
    return f[y, x], h[y, x], uncertainty[0].cpu().numpy()[y, x]


def scores(directions):
    # CA-Homo takes the pointwise minimum across its two predicted directions.
    # The forward-only row separately exposes that metric's direction allowance.
    def error(fields):
        return np.min(
            [
                np.linalg.norm(field - truth, axis=1)
                for field, (_, _, _, truth) in zip(fields, directions)
            ],
            axis=0,
        )

    dense = error([f for f, _, _, _ in directions])
    plane = error([h for _, h, _, _ in directions])
    yield "dense", dense.mean()
    yield "plane", plane.mean()
    yield "oracle_pair", min(dense.mean(), plane.mean())
    yield "oracle_point", np.minimum(dense, plane).mean()
    yield "half_blend", error([(f + h) / 2 for f, h, _, _ in directions]).mean()
    for threshold in (0.1, 0.5, 1.0, 2.0, 4.0):
        fields = [np.where((u > threshold)[:, None], h, f) for f, h, u, _ in directions]
        yield f"log_scale_gt_{threshold:g}", error(fields).mean()


def ca_rows(net, unit, args):
    category, video, paths = unit
    anns = [np.load(p, allow_pickle=True).item() for p in paths[: args.limit]]
    folder = frames(video, {a[k] for a in anns for k in ("path1", "path2")})
    for path, ann in zip(paths, anns):
        imgs = [
            cv2.resize(cv2.imread(str(folder / ann[k])), (640, 360))
            for k in ("path1", "path2")
        ]
        src, dst = np.asarray(ann["matche_pts"][:6]).transpose(1, 0, 2)
        directions = [
            (*estimates(net, imgs, src, args.device), dst - src),
            (*estimates(net, imgs[::-1], dst, args.device), src - dst),
        ]
        for metric, preds in [("pme", directions), ("forward", directions[:1])]:
            for method, value in scores(preds):
                yield dict(
                    category=category,
                    sequence=video,
                    pair=path.stem,
                    metric=metric,
                    method=method,
                    error=value,
                )


def tum_rows(net, name, args):
    folder = Path("data/tum-fr3") / ("rgbd_dataset_freiburg3_" + name)
    grid = np.column_stack((X.ravel(), Y.ravel()))
    for n, pair in enumerate(evaluation_pairs(folder, gaps=(3,)), start=1):
        _, i, j, _, _, paths, _, truth, valid, _ = pair
        imgs = [cv2.imread(str(path)) for path in paths]
        directions = [(*estimates(net, imgs, grid[valid], args.device), truth[valid])]
        for method, value in scores(directions):
            yield dict(
                category="tum",
                sequence=name,
                pair=f"{i}-{j}",
                metric="epe",
                method=method,
                error=value,
            )
        if args.limit and n >= args.limit:
            return


def main(args):
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    net = predictor("sea_uncertainty", args.device)
    tasks = (
        [(v, ca_rows(net, (c, v, paths), args)) for c, v, paths in selected("dev", 0)]
        if args.dataset == "ca"
        else [(s, tum_rows(net, s, args)) for s in SPLITS["dev"]]
    )
    for name, rows in tasks:
        dest = out / (name + ".csv")
        if dest.exists():
            continue
        tmp = dest.with_suffix(".partial.csv")
        with tmp.open("w") as f:
            writer = None
            for idx, row in enumerate(rows):
                if not np.isfinite(row["error"]):
                    raise ValueError(row)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                if idx % 1000 == 0:
                    f.flush()
            if writer is None:
                raise ValueError(name)
        tmp.replace(dest)
        print(name, idx + 1, flush=True)
        if args.limit:
            return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["ca", "tum"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--limit", type=int)
    with torch.inference_mode():
        main(p.parse_args())
