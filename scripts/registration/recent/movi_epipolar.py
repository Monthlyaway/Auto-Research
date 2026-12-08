"""Measure the RGB-estimated and true epipolar direction available to a camera-flow predictor."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from tfrecord.reader import example_loader

from confirmation import write_rows
from movi_camera import FIELDS, XY, camera, example, metrics


def cross_matrix(t):
    x, y, z = t
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def true_fundamental(focal, rot, pos, i, j):
    # Blender camera axes -> OpenCV, for both relative rotation and translation.
    flips = np.diag([1, -1, -1])
    rotation = flips @ rot[j].T @ rot[i] @ flips
    trans = flips @ rot[j].T @ (pos[i] - pos[j])
    if np.linalg.norm(trans) < 1e-10:
        return None
    k = np.array([[focal, 0, 127.5], [0, focal, 127.5], [0, 0, 1]])
    inv = np.linalg.inv(k)
    return inv.T @ cross_matrix(trans) @ rotation @ inv


def estimated_fundamental(points, dense):
    params = cv2.UsacParams()
    params.threshold = 1.0
    params.confidence = 0.999
    params.maxIterations = 2000
    params.score = cv2.SCORE_METHOD_MAGSAC
    params.randomGeneratorState = 23
    params.isParallel = False
    # Fixed 8px fit spacing. Prediction and scoring still use all grid locations.
    ix = np.arange(len(points)).reshape(64, 64)[::2, ::2].ravel()
    try:
        f, _ = cv2.findFundamentalMat(points[ix], (points + dense)[ix], params)
    except cv2.error as exc:
        # USAC can raise this assertion when no nondegenerate model was found.
        if exc.func != "setModelParameters" or "!model.empty()" not in exc.err:
            raise
        return None
    return f


def directions(matrix, pixels):
    normals = np.zeros_like(pixels, dtype=float)
    if matrix is None or matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        return normals, np.zeros(len(pixels)), np.zeros(len(pixels), dtype=bool)
    lines = np.column_stack((pixels, np.ones(len(pixels)))) @ matrix.T
    scale = np.linalg.norm(lines[:, :2], axis=1)
    good = scale > max(1e-14, 1e-9 * scale.max())
    lines[good] /= scale[good, None]
    normals[good] = lines[good, :2]
    return normals, lines[:, 2], good


def choices(matrix, pixels, dense, plane, truth, valid, diagnostic):
    n, offset, good = directions(matrix, pixels)
    perp = np.sum(n * (pixels + dense), axis=1) + offset
    pt = dense - perp[:, None] * n
    if diagnostic and good.any():
        check = abs(np.sum(n * (pixels + truth), axis=1) + offset)
        max_err = float(np.max(check[good & valid]))
        if max_err > 1e-5:
            raise ValueError(("Known static points off true epipolar lines", max_err))
    # Same plane fallback for all epipolar variants with unobservable direction.
    yield "project", np.where(good[:, None], pt, plane), int((~good).sum())
    yield (
        "gate",
        np.where((good & (np.abs(perp) <= 1.0))[:, None], dense, plane),
        int((~good).sum()),
    )
    weight = 1 / (1 + perp**2)
    yield "soft", plane + (dense - plane) * (good * weight)[:, None], int((~good).sum())


def rows(path, cache, smoke):
    pixels = XY.astype(float)
    for record in example_loader(str(path), None, description=FIELDS):
        scene = record["metadata/video_name"].decode()
        focal, rot, pos, _ = camera(record)
        with np.load(cache / (scene + ".npz")) as ds:
            dense, plane, cached_truth = [
                ds[k].transpose(0, 2, 3, 1).reshape(12, -1, 2)
                for k in ("dense", "plane", "truth")
            ]
        for i, j, truth, valid, _, moving, bg, _ in example(record):
            d, p = dense[i // 2], plane[i // 2]
            if not np.allclose(truth, cached_truth[i // 2], atol=1e-5, rtol=1e-6):
                raise ValueError((scene, i))
            tic = perf_counter()
            fit = estimated_fundamental(pixels, d)
            fit_ms = (perf_counter() - tic) * 1000
            exact = true_fundamental(focal, rot, pos, i, j)
            for source, f in [("rgb", fit), ("pose", exact)]:
                for name, field, fallback in choices(
                    f, pixels, d, p, truth, valid, source == "pose"
                ):
                    yield dict(
                        scene=scene,
                        frame=i,
                        target=j,
                        method=source + "_" + name,
                        undefined_lines=fallback,
                        fit_ms=fit_ms if source == "rgb" else "",
                        **metrics(field, truth, valid, moving, bg),
                    )
            if smoke:
                return


def run(a):
    manifest = json.loads((a.data / "validation-manifest.json").read_text())
    if len(manifest) != 64:
        raise ValueError("Incomplete validation")
    a.output.mkdir(exist_ok=True, parents=True)
    cfg = dict(
        source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        opencv=cv2.__version__,
        cache=json.loads((a.cache / "config.json").read_text()),
        smoke=a.smoke,
    )
    meta = a.output / "config.json"
    if meta.exists() and json.loads(meta.read_text()) != cfg:
        raise ValueError(meta)
    meta.write_text(json.dumps(cfg, indent=2) + "\n")
    for entry in manifest[:1] if a.smoke else manifest:
        path = a.data / Path(entry["name"]).name
        dest = a.output / (path.name + ".csv")
        if not dest.exists():
            write_rows(dest, rows(path, a.cache, a.smoke))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/movi_e/256x256/1.0.0"))
    p.add_argument(
        "--cache", type=Path, default=Path("outputs/movi-learn-cache-v1/validation")
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
