"""Measure the continuous blend class and fit its exact training-only global control."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


def terms(d, p, t):
    v = p - d
    residual = d - t
    return ((residual * residual).sum(1), (residual * v).sum(1), (v * v).sum(1))


def errors(a, b, c, w):
    return np.sqrt(np.maximum(0.0, a + 2 * b * w + c * w**2))


def read(cache, split):
    folder = cache / split
    ids = json.loads((folder / "scenes.json").read_text())
    for name in ids:
        with np.load(folder / (name + ".npz")) as f:
            fields = [f[k].astype(np.float64) for k in ("dense", "plane", "truth")]
            yield name, terms(*fields), f["valid"], f["moving"], f["background"]


def run(args):
    # The common-weight EPE is convex. Fit on training only, weighting each pair equally.
    blocks = []
    for _, (a, b, c), v, _, _ in read(args.cache, "train"):
        weight = np.broadcast_to(1.0 / v.sum((1, 2))[:, None, None], v.shape)
        blocks.append(np.stack((a[v], b[v], c[v], weight[v])))
    joined = np.concatenate(blocks, axis=1)
    n = len(blocks) * 12

    def objective(w):
        return (errors(*joined[:3], w) * joined[3]).sum() / n

    opt = minimize_scalar(
        objective, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-7}
    )
    if not opt.success:
        raise ValueError(opt.message)
    global_w = min((0.0, float(opt.x), 1.0), key=objective)
    print(
        "training scenes",
        len(blocks),
        "global weight",
        global_w,
        "EPE",
        objective(global_w),
        flush=True,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "global.json").write_text(
        json.dumps(
            dict(
                weight=global_w,
                train_epe=objective(global_w),
                train_scenes=len(blocks),
                train_pairs=n,
            ),
            indent=2,
        )
        + "\n"
    )
    del blocks, joined
    rows = []
    for name, (a, b, c), v, moving, bg in read(args.cache, args.split):
        w = np.divide(-b, c, out=np.zeros_like(b), where=c > 0).clip(0, 1)
        fields = dict(
            dense=errors(a, b, c, 0.0),
            plane=errors(a, b, c, 1.0),
            half_blend=errors(a, b, c, 0.5),
            exact_train_scalar=errors(a, b, c, global_w),
            continuous_point_oracle=errors(a, b, c, w),
            binary_point_oracle=np.minimum(errors(a, b, c, 0), errors(a, b, c, 1)),
        )
        if (
            fields["continuous_point_oracle"] > fields["binary_point_oracle"] + 1e-8
        ).any():
            raise ValueError(name)
        for field, e in fields.items():
            for tag, mask in [
                ("all", v),
                ("moving", v & moving),
                ("background", v & bg),
            ]:
                counts = mask.sum((1, 2))
                valid = counts > 0
                per = (e * mask).sum((1, 2)) / counts.clip(1)
                rows.append(
                    dict(
                        scene=name,
                        method=field,
                        subset=tag,
                        pairs=int(valid.sum()),
                        epe=per[valid].mean() if valid.any() else np.nan,
                    )
                )
    scores = pd.DataFrame(rows)
    if scores.scene.nunique() != {"validation": 250, "test": 999}[args.split]:
        raise ValueError("Incomplete split")
    scores.to_csv(
        args.output / (args.split + "-scenes.csv.gz"),
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    print(
        scores.groupby(["subset", "method"]).epe.mean().unstack().round(5).to_string()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("outputs/movi-learn-cache-v1"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    run(p.parse_args())
