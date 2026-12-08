"""Evaluate released two-view depth and pose on MOVi-E camera displacement."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import torch
from tfrecord.reader import example_loader

from movi_camera import FIELDS, X, Y, XY, example, image, metrics
from tum import fit_pose
from tum_da3 import predictor


def run(args):
    manifest = json.loads((args.data / (args.split + "-manifest.json")).read_text())
    if len(manifest) != {"validation": 64, "test": 256}[args.split]:
        raise ValueError("Missing official shards")
    estimate = predictor(XY, X, Y, fit_pose, use_ray_pose=args.head == "ray")
    args.output.mkdir(parents=True, exist_ok=True)
    for item in manifest[:1] if args.smoke else manifest:
        path = args.data / Path(item["name"]).name
        dest = args.output / (path.name + ".csv")
        if dest.exists():
            continue
        tmp = dest.with_suffix(".partial.csv")
        with tmp.open("w") as stream:
            writer = None
            for record in example_loader(str(path), None, description=FIELDS):
                for i, j, truth, valid, _, moving, bg, _ in example(record):
                    imgs = [image(record, k, "video") for k in (i, j)]
                    for name, field, ms, failed in estimate(imgs, None):
                        row = dict(
                            scene=record["metadata/video_name"].decode(),
                            frame=i,
                            target=j,
                            method=name,
                            ms=ms,
                            fallback=failed,
                            **metrics(field, truth, valid, moving, bg),
                        )
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=row.keys())
                            writer.writeheader()
                        writer.writerow(row)
                    if args.smoke:
                        break
                if args.smoke:
                    break
            if writer is None:
                raise ValueError(path)
        tmp.replace(dest)
        print(path.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/movi_e/256x256/1.0.0"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=["validation", "test"], required=True)
    p.add_argument("--head", choices=["camera", "ray"], required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    with torch.inference_mode():
        run(args)
