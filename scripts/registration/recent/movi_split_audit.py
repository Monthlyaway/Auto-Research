"""Hash every decoded RGB frame before interpreting an official cross-split collision."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from tfrecord.reader import example_loader
from movi_camera import image


def decode_shard(path):
    cv2.setNumThreads(1)
    examples = {}
    low = {}
    for row in example_loader(
        str(path), None, description=["video", "metadata/video_name"]
    ):
        name = row["metadata/video_name"].decode()
        values = []
        for k in range(24):
            f = image(row, k, "video")
            h = sha256(f.tobytes()).hexdigest()
            values.append(h)
            if f.max() <= 4:
                low[h] = dict(min=int(f.min()), max=int(f.max()), std=float(f.std()))
        if name in examples:
            raise ValueError(path)
        examples[name] = values
    return examples, low


def run(a):
    frames = defaultdict(list)
    pairs = defaultdict(list)
    low = {}
    digest = {}
    counts = {}
    with ProcessPoolExecutor(4) as pool:
        for split in ["train", "validation", "test"]:
            manifest = json.loads((a.data / (split + "-manifest.json")).read_text())
            all_frames = {}
            for examples, black in pool.map(
                decode_shard, [a.data / Path(m["name"]).name for m in manifest]
            ):
                if all_frames.keys() & examples.keys():
                    raise ValueError(split)
                all_frames.update(examples)
                low.update(black)
            endpoints = {s: [f[0], f[-1]] for s, f in all_frames.items()}
            if endpoints != json.loads(
                (a.cache / split / "fingerprints.json").read_text()
            ):
                raise ValueError("Endpoint mismatch")
            digest[split] = sha256(
                json.dumps(all_frames, sort_keys=True).encode()
            ).hexdigest()
            counts[split] = len(all_frames)
            for scene, hs in all_frames.items():
                for k, h in enumerate(hs):
                    frames[h].append([split, scene, k])
                for i in range(0, 24, 2):
                    pairs[hs[i], hs[i + 1]].append([split, scene, i])

    def overlap(items):
        return len({r[0] for r in items}) > 1

    data = dict(
        scenes=counts,
        decoded_rgb_frames=sum(counts.values()) * 24,
        ordered_pairs=sum(counts.values()) * 12,
        full_partition_digests=digest,
        shared_frames={
            h: dict(occurrences=z, pixel_stats=low.get(h))
            for h, z in frames.items()
            if overlap(z)
        },
        shared_ordered_pairs=[
            dict(hashes=list(h), occurrences=z) for h, z in pairs.items() if overlap(z)
        ],
        low_intensity_occurrences=sum(len(frames[h]) for h in low),
    )
    a.output.parent.mkdir(exist_ok=True, parents=True)
    a.output.write_text(json.dumps(data, indent=2) + "\n")
    print(
        "Frames, shared frame hashes, shared ordered pairs",
        data["decoded_rgb_frames"],
        len(data["shared_frames"]),
        len(data["shared_ordered_pairs"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/movi_e/256x256/1.0.0"))
    p.add_argument("--cache", type=Path, default=Path("outputs/movi-learn-cache-v1"))
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
