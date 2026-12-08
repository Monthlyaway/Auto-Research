"""Check how much independently moving flow can be suppressed by ordinary video medians."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from confirmation import write_rows
from movi_learn import Blend, fingerprints, paths


def time_median(field, order, causal):
    # Each item is flow over one frame. Source frames are two frames apart.
    result = np.empty_like(field)
    for t, idx in enumerate(order):
        start, end = (t - 4, t + 1) if causal else (t - 2, t + 3)
        neighbors = order[max(start, 0) : min(end, len(field))]
        result[idx] = np.median(field[neighbors], axis=0)
    return result


def spatial_median(field):
    # Filter each 64 x 64 scoring-grid component independently.
    return np.stack([np.stack([cv2.medianBlur(c, 5) for c in pair]) for pair in field])


def candidates(dense, plane, learned):
    order = np.arange(len(dense))
    shuffled = np.random.default_rng(23).permutation(order)
    yield "dense", dense
    yield "plane", plane
    yield "spatial_89", learned
    yield "spatial_median5", spatial_median(dense)
    yield "dense_past5", time_median(dense, order, True)
    yield "dense_center5", time_median(dense, order, False)
    residual = dense - plane
    yield "residual_past5", plane + time_median(residual, order, True)
    yield "residual_center5", plane + time_median(residual, order, False)
    yield "residual_shuffled5", plane + time_median(residual, shuffled, False)
    yield "learned_center5", time_median(learned, order, False)


def score(scene, model, smoke):
    with np.load(scene) as d:
        dense, plane, features = [d[k] for k in ["dense", "plane", "features"]]
        if dense.shape != (12, 2, 64, 64) or plane.shape != dense.shape:
            raise ValueError(scene)
        learned = model(
            *(torch.from_numpy(v) for v in [features, dense, plane])
        ).numpy()
        fields = {}
        iterator = candidates(dense, plane, learned)
        while True:
            tic = perf_counter()
            try:
                key, f = next(iterator)
            except StopIteration:
                break
            fields[key] = (f, (perf_counter() - tic) * 1000 / len(dense))
        truth, valid = d["truth"], d["valid"]
        groups = {
            "all": valid,
            "background": valid & d["background"],
            "moving": valid & d["moving"],
        }
        err = {key: np.linalg.norm(f - truth, axis=1) for key, (f, _) in fields.items()}
        # These two measurements explicitly use the target and only diagnose headroom.
        err["oracle_spatial_or_temporal"] = np.minimum(
            err["spatial_89"], err["residual_center5"]
        )
        err["target_center5"] = np.linalg.norm(
            time_median(truth, np.arange(12), False) - truth, axis=1
        )
        for key, e in err.items():
            if not np.isfinite(e[valid]).all():
                raise ValueError((scene, key))
            for subset, mask in groups.items():
                count = mask.sum((1, 2))
                vals = (e * mask).sum((1, 2)) / count.clip(min=1)
                for i in range(1 if smoke else len(dense)):
                    yield dict(
                        scene=scene.stem,
                        frame=2 * i,
                        method=key,
                        subset=subset,
                        points=int(count[i]),
                        epe=float(vals[i]) if count[i] else "",
                        median_filter_ms=fields[key][1]
                        if key in fields and key not in ("spatial_89", "dense", "plane")
                        else "",
                    )


def run(a):
    files = paths(a.cache, a.split)
    if len(files) != {"validation": 250, "test": 999}[a.split]:
        raise ValueError(a.split)
    excluded = fingerprints(a.train_cache, "train")
    if a.split == "test":
        excluded |= fingerprints(a.train_cache, "validation")
    if excluded & fingerprints(a.cache, a.split):
        raise ValueError("Shared frames across splits")
    a.output.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.model, weights_only=True, map_location="cpu")
    model = Blend("spatial").eval()
    model.load_state_dict(ck["model"])
    config = dict(
        code=sha256(Path(__file__).read_bytes()).hexdigest(),
        checkpoint=sha256(a.model.read_bytes()).hexdigest(),
        split=a.split,
        cache=json.loads((a.cache / a.split / "config.json").read_text()),
        threads=torch.get_num_threads(),
        smoke=a.smoke,
    )
    cfg = a.output / "config.json"
    if cfg.exists() and json.loads(cfg.read_text()) != config:
        raise ValueError(cfg)
    cfg.write_text(json.dumps(config, indent=2) + "\n")
    for f in files[:1] if a.smoke else files:
        dest = a.output / (f.stem + ".csv")
        if not dest.exists():
            write_rows(dest, score(f, model, a.smoke))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("outputs/movi-learn-cache-v1"))
    p.add_argument(
        "--train-cache", type=Path, default=Path("outputs/movi-learn-cache-v1")
    )
    p.add_argument(
        "--model", type=Path, default=Path("outputs/movi-learn-v1/spatial-89/best.pt")
    )
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode():
        run(p.parse_args())
