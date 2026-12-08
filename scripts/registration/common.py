"""HPatches scene split and image conventions shared by all estimators."""
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

DATA = Path("data/hpatches/hpatches-sequences-release")
# Glue Factory excludes these large sequences in published evaluations.
EXCLUDED = {"i_contruction", "i_crownnight", "i_dc", "i_pencils", "i_whitebuilding",
            "v_artisans", "v_astronautis", "v_talent"}


def scenes(split):
    available = sorted(p for p in DATA.iterdir() if p.is_dir() and p.name not in EXCLUDED)
    if len(available) != 108:
        raise ValueError(f"Expected 108 scenes, found {len(available)}")
    subset = []
    for kind in "iv":
        group = [p for p in available if p.name.startswith(kind + "_")]
        ordered = sorted(group, key=lambda p: sha256(("registration-v1/" + p.name).encode()).digest())
        subset += ordered[:12] if split == "dev" else ordered[12:]
    return sorted(subset)


def read_image(folder, index):
    original = cv2.imread(str(folder / f"{index}.ppm"), cv2.IMREAD_GRAYSCALE)
    h, w = original.shape
    factor = 480 / min(h, w)
    size = (round(w * factor), round(h * factor))
    resized = cv2.resize(original, size, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
    sx, sy = size[0] / w, size[1] / h
    # OpenCV pixel centers have integer coordinates, including after resize.
    transform = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.]])
    return resized, transform


def warp(points, matrix):
    points_h = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    with np.errstate(invalid="ignore", divide="ignore"):
        return points_h[:, :2] / points_h[:, 2:]


def corners(shape):
    h, w = shape
    return np.array([[0., 0.], [w, 0.], [w, h], [0., h]])


def corner_error(model, truth, shape):
    if model is None or not np.isfinite(model).all():
        return np.inf
    pts = corners(shape)
    err = np.linalg.norm(warp(pts, model) - warp(pts, truth), axis=1).mean()
    return float(err) if np.isfinite(err) else np.inf
