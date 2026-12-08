"""Pair compact CamFlow input frames with the existing MOVi camera-label cache."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from tfrecord.reader import example_loader

from movi_camera import image


def gray(frame):
    mean = np.array([118.93, 113.97, 102.60])
    std = np.array([69.85, 68.81, 72.45])
    return ((frame - mean) / std).mean(axis=2)


def run(a):
    source = json.loads((a.data / (a.split + "-manifest.json")).read_text())
    dest = a.output / a.split
    dest.mkdir(parents=True, exist_ok=True)
    ids = {}
    for item in source:
        f = a.data / Path(item["name"]).name
        for record in example_loader(
            str(f), None, description=["video", "metadata/video_name"]
        ):
            name = record["metadata/video_name"].decode()
            if name in ids:
                raise ValueError(name)
            frames = [image(record, i, "video") for i in range(24)]
            ids[name] = [sha256(frames[i].tobytes()).hexdigest() for i in [0, 23]]
            out = dest / (name + ".npy")
            if not out.exists():
                arr = np.stack([gray(im).astype(np.float32) for im in frames])
                tmp = out.with_suffix(".tmp.npy")
                np.save(tmp, arr)
                tmp.replace(out)
        print(a.split, f.name, len(ids), flush=True)
    if len(ids) != {"train": 306, "validation": 250, "test": 999}[a.split]:
        raise ValueError(len(ids))
    (dest / "fingerprints.json").write_text(json.dumps(ids, sort_keys=True) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["train", "validation", "test"], required=True)
    p.add_argument("--data", type=Path, default=Path("data/movi_e/256x256/1.0.0"))
    p.add_argument("--output", type=Path, default=Path("outputs/movi-gray"))
    a = p.parse_args()
    cv2.setNumThreads(1)
    run(a)
