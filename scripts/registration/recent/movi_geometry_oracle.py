"""Measure observable and answer-aware combinations of RGB geometry with optical flow."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from tfrecord.reader import example_loader

from confirmation import write_rows
from movi_camera import FIELDS, X, Y, XY, example, image, metrics
from movi_learn_cache import feature_maps
from tum import fit_pose
from tum_da3 import predictor


def rows(shard, model, cache, smoke):
    for record in example_loader(str(shard), None, description=FIELDS):
        scene = record["metadata/video_name"].decode()
        with np.load(cache / (scene + ".npz")) as ds:
            dense = ds["dense"].transpose(0, 2, 3, 1).reshape(12, -1, 2)
        for n, (i, j, truth, valid, _, moving, bg, seg) in enumerate(example(record)):
            images = [image(record, k, "video") for k in (i, j)]
            estimates = {name: field for name, field, _, _ in model(images, None)}
            rigid = estimates["da3_sea_pnp"]
            flow = dense[n]
            diff = rigid - flow
            ed, er = [np.linalg.norm(f - truth, axis=1) for f in (flow, rigid)]
            den = np.sum(diff * diff, axis=1)
            w = np.divide(
                np.sum((truth - flow) * diff, axis=1),
                den,
                out=np.zeros_like(den),
                where=den > 0,
            ).clip(0, 1)
            instance = np.zeros(len(flow), bool)
            for obj in np.unique(seg[valid]):
                m = seg == obj
                instance[m] = er[m & valid].mean() < ed[m & valid].mean()
            # Use the actual RGB pair to compare the brightness at the two proposed matches.
            maps = feature_maps(*images, flow, rigid, np.zeros(len(flow)), XY, X.shape)
            photo = maps[9].ravel() < maps[8].ravel()
            candidates = [
                ("dense", flow),
                ("rigid", rigid),
                ("photo_choice", np.where(photo[:, None], rigid, flow)),
                ("instance_choice", np.where(instance[:, None], rigid, flow)),
                ("point_choice", np.where((er < ed)[:, None], rigid, flow)),
                ("continuous_choice", flow + diff * w[:, None]),
                ("tossed_mask_choice", np.where(moving[:, None], rigid, flow)),
            ]
            for name, f in candidates:
                yield dict(
                    scene=scene,
                    frame=i,
                    target=j,
                    method=name,
                    **metrics(f, truth, valid, moving, bg),
                )
            if smoke:
                return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/movi_e/256x256/1.0.0"))
    p.add_argument(
        "--cache", type=Path, default=Path("outputs/movi-learn-cache-v1/validation")
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    shards = sorted(a.data.glob("movi_e-validation.tfrecord-*-of-00064"))
    if len(shards) != 64:
        raise ValueError("Incomplete validation shards")
    a.output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        net = predictor(XY, X, Y, fit_pose)
        for shard in shards[:1] if a.smoke else shards:
            dst = a.output / (shard.name + ".csv")
            if not dst.exists():
                write_rows(dst, rows(shard, net, a.cache, a.smoke))
            print(shard.name, flush=True)
