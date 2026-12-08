"""Apply a known target-image translation to cached fields or rendered RGB, using common support."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from tfrecord.reader import example_loader

from confirmation import write_rows
from flow_baselines import predictor
from movi_camera import FIELDS, XY, X, example, image
from movi_learn import paths
from movi_learn_cache import feature_maps
from movi_transfer import load_model
from selection_dev import estimates


SHIFTS = [(8, 0), (-8, 0), (0, 8), (0, -8)]


def predictions(models, dense, plane, features, device):
    d, p, x = [
        torch.from_numpy(np.ascontiguousarray(v)).to(device)
        for v in (dense, plane, features)
    ]
    return {
        "dense": dense,
        "plane": plane,
        **{k: m(x, d, p).cpu().numpy() for k, m in models.items()},
    }


def measure(
    scene,
    frames,
    delta,
    truth,
    valid,
    prediction,
    original,
    moving,
    background,
    elapsed,
):
    shift = np.array(delta).reshape(1, 2, 1, 1)
    for k, field in prediction.items():
        e = np.linalg.norm(field - (truth + shift), axis=1)
        equiv = np.linalg.norm(field - shift - original[k], axis=1)
        if not np.isfinite(e[valid]).all():
            raise ValueError((scene, k))
        for subset, mask in [
            ("all", valid),
            ("moving", valid & moving),
            ("background", valid & background),
        ]:
            for n, frame in enumerate(frames):
                v = mask[n]
                yield dict(
                    scene=scene,
                    frame=frame,
                    dx=delta[0],
                    dy=delta[1],
                    method=k,
                    subset=subset,
                    points=int(v.sum()),
                    epe=e[n][v].mean() if v.any() else "",
                    equivariance_error=equiv[n][v].mean() if v.any() else "",
                    candidate_ms=elapsed,
                )


def support(truth, valid):
    xy = XY.T.reshape(1, 2, *X.shape)
    target = truth + xy
    return valid & ((target >= 8) & (target <= 247)).all(1)


def cached(scene, models, device, smoke):
    with np.load(scene) as ds:
        d, p, t, x, m, b = [
            ds[k]
            for k in ("dense", "plane", "truth", "features", "moving", "background")
        ]
        v = support(t, ds["valid"])
        frames = list(range(0, 24, 2))
        orig = predictions(models, d, p, x, device)
        yield from measure(scene.stem, frames, (0, 0), t, v, orig, orig, m, b, "")
        for delta in SHIFTS:
            shift = np.array(delta, dtype=np.float32).reshape(1, 2, 1, 1)
            # Flow disagreement, source appearance and corresponding brightness errors
            # are held fixed in this intervention at the cached observation interface.
            obs = x.copy()
            obs[:, :2] = np.arcsinh(d + shift)
            pred = predictions(models, d + shift, p + shift, obs, device)
            yield from measure(scene.stem, frames, delta, t, v, pred, orig, m, b, "")


def rgb_rows(path, models, net, device, smoke):
    def estimate(frames):
        tic = perf_counter()
        d, p, u = estimates(net, frames, XY, device)
        ms = (perf_counter() - tic) * 1000
        x = feature_maps(*frames, d, p, u, XY, X.shape)[None].astype(np.float16)
        d, p = [v.T.reshape(1, 2, *X.shape) for v in (d, p)]
        return predictions(models, d, p, x, device), ms

    for record in example_loader(str(path), None, description=FIELDS):
        scene = record["metadata/video_name"].decode()
        for i, j, t, v, _, m, b, _ in example(record):
            imgs = [image(record, n, "video") for n in (i, j)]
            t = t.T.reshape(1, 2, *X.shape)
            v, m, b = [u.reshape(1, *X.shape) for u in (v, m, b)]
            v = support(t, v)
            orig, ms = estimate(imgs)
            yield from measure(scene, [i], (0, 0), t, v, orig, orig, m, b, ms)
            for delta in SHIFTS:
                dx, dy = delta
                tf = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
                shifted = cv2.warpAffine(
                    imgs[1],
                    tf,
                    (256, 256),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                pred, ms = estimate([imgs[0], shifted])
                yield from measure(scene, [i], delta, t, v, pred, orig, m, b, ms)
            if smoke:
                return


def run(a):
    models = {p.name: load_model(p, a.device) for p in a.runs}
    if len(models) != len(a.runs):
        raise ValueError("Duplicate checkpoint names")
    config = dict(
        mode=a.mode,
        split=a.split,
        smoke=a.smoke,
        device=a.device,
        shifts=SHIFTS,
        gpu=torch.cuda.get_device_name() if a.device == "cuda" else None,
        code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        models={
            p.name: sha256((p / "best.pt").read_bytes()).hexdigest() for p in a.runs
        },
    )
    a.output.mkdir(exist_ok=True, parents=True)
    cfg = a.output / "config.json"
    packed = json.dumps(config, indent=2) + "\n"
    if cfg.exists() and cfg.read_text() != packed:
        raise ValueError(cfg)
    cfg.write_text(packed)
    if a.mode == "cached":
        fs = paths(a.cache, a.split)
        n = {"train": 306, "validation": 250, "test": 999}[a.split]
        if len(fs) != n:
            raise ValueError("Incomplete cache")
        for f in fs[:1] if a.smoke else fs:
            dest = a.output / (f.stem + ".csv")
            if not dest.exists():
                write_rows(dest, cached(f, models, a.device, a.smoke))
    else:
        manifest = json.loads((a.data / (a.split + "-manifest.json")).read_text())
        if len(manifest) != {"train": 32, "validation": 64, "test": 256}[a.split]:
            raise ValueError("Incomplete shards")
        net = predictor("sea_uncertainty", a.device)
        for ent in manifest[:1] if a.smoke else manifest:
            f = a.data / Path(ent["name"]).name
            dest = a.output / (f.name + ".csv")
            if not dest.exists():
                write_rows(dest, rgb_rows(f, models, net, a.device, a.smoke))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["cached", "rgb"], required=True)
    p.add_argument(
        "--split", choices=["train", "validation", "test"], default="validation"
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--data", type=Path, default=Path("data/movi_e/256x256/1.0.0"))
    p.add_argument("--cache", type=Path, default=Path("outputs/movi-learn-cache-v1"))
    p.add_argument(
        "--runs",
        type=Path,
        nargs="+",
        default=[Path("outputs/movi-learn-v1/spatial-89")],
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode():
        run(a)
