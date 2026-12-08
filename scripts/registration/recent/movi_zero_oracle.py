"""Test whether allowing shrinkage toward zero changes the attainable two-flow error."""

import argparse
from pathlib import Path
import numpy as np

from confirmation import write_rows
from movi_learn import paths


def segment(a, b, target):
    d = b - a
    den = (d * d).sum(axis=1)
    u = np.divide(
        ((target - a) * d).sum(axis=1), den, out=np.zeros_like(den), where=den > 0
    ).clip(0.0, 1.0)
    return np.linalg.norm(a + u[:, None] * d - target, axis=1)


def cross(a, b):
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def errors(d, p, t, plane_mean=False):
    zero = np.zeros_like(d)
    original = segment(d, p, t)
    dz = segment(zero, d, t)
    pz = segment(zero, p, t)
    # t = alpha*d + beta*p with alpha,beta >= 0 and alpha+beta <= 1.
    det = cross(d, p)
    good = abs(det) > 1e-12
    a = np.divide(cross(t, p), det, out=np.zeros_like(det), where=good)
    b = np.divide(cross(d, t), det, out=np.zeros_like(det), where=good)
    inside = good & (a >= 0) & (b >= 0) & (a + b <= 1)
    hull = np.where(inside, 0, np.minimum(original, np.minimum(dz, pz)))
    e0 = np.linalg.norm(t, axis=1)
    result = {
        "dense": np.linalg.norm(d - t, axis=1),
        "plane": np.linalg.norm(p - t, axis=1),
        "zero": e0,
        "dense_plane_segment": original,
        "dense_zero_segment": dz,
        "plane_zero_segment": pz,
        "dense_plane_or_zero": np.minimum(e0, original),
        "triangle": hull,
    }
    if plane_mean:
        # Subtracting a common anchor turns its three-vertex oracle into the
        # already computed hull with zero as the third vertex.
        anchor = p.mean(axis=(2, 3), keepdims=True)
        result["plane_mean"] = np.linalg.norm(anchor - t, axis=1)
        result["plane_mean_triangle"] = errors(d - anchor, p - anchor, t - anchor)[
            "triangle"
        ]
    return result


def run(a):
    fs = paths(a.cache, "validation")
    if len(fs) != 250:
        raise ValueError("Incomplete validation")

    def rows():
        for f in fs[:1] if a.smoke else fs:
            with np.load(f) as data:
                d, p, t = [
                    data[k].astype(np.float64) for k in ["dense", "plane", "truth"]
                ]
                valid = data["valid"]
                masks = {
                    "all": valid,
                    "moving": valid & data["moving"],
                    "background": valid & data["background"],
                }
                for method, e in errors(d, p, t, a.plane_mean).items():
                    if not np.isfinite(e[valid]).all():
                        raise ValueError(f)
                    for sub, m in masks.items():
                        count = m.sum((1, 2))
                        good = count > 0
                        pair = (e * m).sum((1, 2)) / count.clip(min=1)
                        yield dict(
                            scene=f.stem,
                            method=method,
                            subset=sub,
                            pairs=good.sum(),
                            epe=pair[good].mean() if good.any() else "",
                        )

    a.output.parent.mkdir(exist_ok=True, parents=True)
    write_rows(a.output, rows())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("outputs/movi-learn-cache-v1"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--plane-mean", action="store_true")
    run(p.parse_args())
