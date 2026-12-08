"""Train simple per-pixel blend controls on the magnitude of dense/plane disagreement."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
import torch

from movi_blend_oracle import errors, read
from movi_learn import Blend, fingerprints, paths


# Fixed widths in original pixels, with open-ended tails.
EDGES = np.exp2(np.arange(-5, 7, dtype=float))


def fit(cache, output):
    parts = []
    for _, (a, b, c), valid, _, _ in read(cache, "train"):
        weight = np.broadcast_to(1 / valid.sum((1, 2))[:, None, None], valid.shape)
        parts.append(np.stack([v[valid] for v in (a, b, c, weight)]))
    if len(parts) != 306:
        raise ValueError("Incomplete training split")
    a, b, c, weight = np.concatenate(parts, axis=1)
    del parts
    magnitude = np.sqrt(c)
    order = np.argsort(magnitude, kind="stable")
    sorted_mag = magnitude[order]
    # At cut k, take the plane at k and above, dense below k.
    dense, plane = errors(a, b, c, 0), errors(a, b, c, 1)
    changes = (weight * (dense - plane))[order].cumsum()
    cuts = np.r_[0, np.flatnonzero(np.diff(sorted_mag)) + 1, len(order)]
    delta = np.r_[0.0, changes][cuts]
    candidates = []
    for high_plane in (True, False):
        risk = (weight * (plane if high_plane else dense)).sum()
        loss = risk + (delta if high_plane else -delta)
        best = int(loss.argmin())
        cut = cuts[best]
        threshold = (
            float(sorted_mag[cut])
            if cut < len(order)
            else float(np.nextafter(sorted_mag[-1], np.inf))
        )
        candidates.append(
            (
                float(loss[best] / (12 * len(paths(cache, "train")))),
                threshold,
                high_plane,
            )
        )
    train_risk, threshold, high_plane = min(candidates)
    bins = np.searchsorted(EDGES, magnitude, side="right")
    weights, counts = [], []
    for label in range(len(EDGES) + 1):
        pick = bins == label
        counts.append(int(pick.sum()))
        if not pick.any():
            weights.append(float(weights[-1] if weights else 0.5))
            continue
        aa, bb, cc, ww = [v[pick] for v in (a, b, c, weight)]

        def objective(w):
            return float(np.dot(errors(aa, bb, cc, w), ww))

        res = minimize_scalar(
            objective, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-7}
        )
        if not res.success:
            raise ValueError(res.message)
        weights.append(float(min([0.0, float(res.x), 1.0], key=objective)))
    record = dict(
        train_scenes=306,
        train_pairs=3672,
        bins=EDGES.tolist(),
        counts=counts,
        weights=weights,
        threshold=threshold,
        high_plane=high_plane,
        threshold_train_epe=train_risk,
    )
    output.mkdir(exist_ok=True, parents=True)
    (output / "fit.json").write_text(json.dumps(record, indent=2) + "\n")


def controls(magnitude, cfg):
    bin_id = np.searchsorted(cfg["bins"], magnitude, side="right")
    plane = magnitude >= cfg["threshold"]
    return {
        "disagreement_cut": plane if cfg["high_plane"] else ~plane,
        "disagreement_bins": np.asarray(cfg["weights"])[bin_id],
    }


def evaluate(args):
    cfg = json.loads((args.output / "fit.json").read_text())
    selected = json.loads((args.checkpoints / "checkpoints.json").read_text())[
        "selected"
    ]
    ck = args.runs / selected / "best.pt"
    state = torch.load(ck, map_location="cpu", weights_only=True)
    m = Blend(state["mode"]).eval()
    m.load_state_dict(state["model"], strict=True)
    global_w = json.loads((args.checkpoints / "global.json").read_text())["weight"]
    listed = paths(args.cache, args.split)
    if len(listed) != {"validation": 250, "test": 999}[args.split]:
        raise ValueError("Incomplete split")
    train_hash = fingerprints(args.train_cache, "train")
    if args.split == "test":
        train_hash |= fingerprints(args.train_cache, "validation")
    if train_hash & fingerprints(args.cache, args.split):
        raise ValueError("Repeated endpoint images")
    rows = []
    with torch.inference_mode():
        for file in listed:
            with np.load(file) as ds:
                d, plane, t = [
                    ds[k].astype(np.float64) for k in ["dense", "plane", "truth"]
                ]
                diff = plane - d
                w = controls(np.linalg.norm(diff, axis=1), cfg)
                x = torch.from_numpy(ds["features"])
                learned = m(
                    x, torch.from_numpy(d).float(), torch.from_numpy(plane).float()
                ).numpy()
                preds = {
                    "dense": d,
                    "plane": plane,
                    "exact_train_scalar": d + global_w * diff,
                    selected: learned,
                    **{k: d + v[:, None] * diff for k, v in w.items()},
                }
                valid = ds["valid"]
                subsets = {
                    "all": valid,
                    "moving": valid & ds["moving"],
                    "background": valid & ds["background"],
                }
                for label, field in preds.items():
                    e = np.linalg.norm(field - t, axis=1)
                    for subset, mask in subsets.items():
                        counts = mask.sum((1, 2))
                        good = counts > 0
                        per = (e * mask).sum((1, 2)) / counts.clip(min=1)
                        rows.append(
                            dict(
                                scene=file.stem,
                                model=label,
                                subset=subset,
                                pairs=int(good.sum()),
                                epe=per[good].mean() if good.any() else np.nan,
                            )
                        )
    frame = pd.DataFrame(rows)
    prefix = (
        args.split
        + "_"
        + json.loads((args.cache / args.split / "config.json").read_text())["device"]
    )
    frame.to_csv(
        args.output / (prefix + "_scenes.csv.gz"),
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    out = []
    for subset, s in frame.groupby("subset"):
        scores = s[s.pairs > 0].pivot(index="scene", columns="model", values="epe")
        if not np.isfinite(scores).all().all():
            raise ValueError(subset)
        draws = np.random.default_rng(2309).integers(
            len(scores), size=(5000, len(scores))
        )
        for base in scores:
            delta = (scores[selected] - scores[base]).to_numpy()
            lo, hi = np.percentile(delta[draws].mean(1), [2.5, 97.5])
            out.append(
                dict(
                    subset=subset,
                    scenes=len(scores),
                    comparator=base,
                    comparator_epe=scores[base].mean(),
                    model=selected,
                    epe=scores[selected].mean(),
                    change=delta.mean(),
                    lo=lo,
                    hi=hi,
                    wins=int((delta < 0).sum()),
                )
            )
    summary = pd.DataFrame(out)
    summary.to_csv(args.output / (prefix + "_summary.csv"), index=False)
    meta = dict(
        checkpoint_sha=sha256(ck.read_bytes()).hexdigest(),
        cache=json.loads((args.cache / args.split / "config.json").read_text()),
        cpu_threads=torch.get_num_threads(),
        fit_sha=sha256((args.output / "fit.json").read_bytes()).hexdigest(),
    )
    (args.output / (prefix + "_config.json")).write_text(
        json.dumps(meta, indent=2) + "\n"
    )
    print(summary.query('subset=="all"').round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", action="store_true")
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument(
        "--train-cache", type=Path, default=Path("outputs/movi-learn-cache-v1")
    )
    p.add_argument("--cache", type=Path, default=Path("outputs/movi-learn-cache-v1"))
    p.add_argument("--runs", type=Path, default=Path("outputs/movi-learn-v1"))
    p.add_argument("--checkpoints", type=Path, default=Path("results/movi_blend"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.fit:
        fit(args.train_cache, args.output)
    evaluate(args)
