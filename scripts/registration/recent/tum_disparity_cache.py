"""Cache RGB-only candidate residuals and independent captured camera targets."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from flow_baselines import predictor
from ca_depth import WEIGHTS
from movi_disparity_cache import disparity_candidate
from movi_learn_cache import feature_maps
from movi_transfer import load_model
from movi_zero_oracle import errors
from selection_dev import estimates
from tum import PIXELS, X, SPLITS, evaluation_pairs
from tum_relative_depth import estimate_disparity

FROZEN = Path("outputs/movi-disparity-models/disparity-89")


def camera_inputs(images, sea, proc, depth, points=PIXELS, x=X, y=None):
    d, p, u = estimates(sea, images, points, "cuda")
    if y is None:
        y = points[:, 1].astype(int).reshape(x.shape)
    disp = estimate_disparity(images[0], proc, depth, "cuda", y, x)
    anchor, fail = disparity_candidate(points, d, disp)
    f = feature_maps(*images, d, p, u, points, x.shape)

    def grid(field):
        return field.T.reshape(2, *x.shape).astype(np.float32)

    rd, rp = grid(d - anchor), grid(p - anchor)
    f[:2] = np.arcsinh(rd)
    return f.astype(np.float16), rd, rp, grid(anchor), fail


def scores(cache, net):
    x, d, p, t = [
        torch.from_numpy(cache[k])[None].cuda()
        for k in ["features", "dense", "plane", "truth"]
    ]
    mask = cache["valid"]
    frozen = net(x, d, p)[0].cpu().numpy()
    d, p, t = [cache[k].astype(np.float64)[None] for k in ["dense", "plane", "truth"]]
    e = errors(d, p, t)
    answer = {
        name: float(e[key][0][mask].mean())
        for name, key in [
            ("disparity", "zero"),
            ("plane", "plane"),
            ("dense", "dense"),
            ("pixel_hull", "triangle"),
            ("dense_disparity_segment", "dense_zero_segment"),
        ]
    }
    answer["synthetic"] = float(np.linalg.norm(t[0] - frozen, axis=0)[mask].mean())
    answer["pair_vertex"] = min(answer[k] for k in ["disparity", "dense", "plane"])
    if answer["pixel_hull"] > min(answer["pair_vertex"], answer["synthetic"]) + 1e-5:
        raise ValueError("Hull containment")
    return answer


def run(a):
    root = a.output
    root.mkdir(exist_ok=True, parents=True)
    config = dict(
        code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        frozen_sha=sha256((FROZEN / "best.pt").read_bytes()).hexdigest(),
        torch=str(torch.__version__),
        hardware=torch.cuda.get_device_name(),
        smoke=a.smoke,
        split=a.split,
        sequences=SPLITS[a.split],
        grid=[60, 80],
        gap=3,
        step=4,
    )
    meta = root / "config.json"
    if meta.exists() and json.loads(meta.read_text()) != config:
        raise ValueError(meta)
    meta.write_text(json.dumps(config, indent=2) + "\n")
    sea = predictor("sea_uncertainty")
    proc = AutoImageProcessor.from_pretrained(
        WEIGHTS, local_files_only=True, use_fast=False
    )
    depth = (
        AutoModelForDepthEstimation.from_pretrained(WEIGHTS, local_files_only=True)
        .cuda()
        .eval()
    )
    frozen = load_model(FROZEN, "cuda")
    for seq in SPLITS[a.split]:
        dest = root / seq
        dest.mkdir(exist_ok=True)
        manifest = dest / "pairs.csv"
        if manifest.exists():
            if a.smoke:
                return
            continue
        hashes = {}
        rows = []
        for _, i, j, ta, tb, files, _, truth, v, vis in evaluation_pairs(
            a.data / ("rgbd_dataset_freiburg3_" + seq), gaps=(3,)
        ):
            path = dest / f"{i}-{j}.npz"
            if not path.exists():
                imgs = [cv2.imread(str(f)) for f in files]
                features, d, p, anchor, fail = camera_inputs(imgs, sea, proc, depth)
                fingerprint = [sha256(im.tobytes()).hexdigest() for im in imgs]
                t = truth.T.reshape(2, *X.shape) - anchor
                if not np.isfinite(t[:, v.reshape(X.shape)]).all():
                    raise ValueError((seq, i))
                t[:, ~v.reshape(X.shape)] = 0
                tmp = path.with_suffix(".partial.npz")
                np.savez_compressed(
                    tmp,
                    features=features,
                    dense=d,
                    plane=p,
                    truth=t.astype(np.float32),
                    valid=v.reshape(X.shape),
                    visible=vis.reshape(X.shape),
                    fingerprint=fingerprint,
                    source_time=ta,
                    target_time=tb,
                    fallback=fail,
                )
                tmp.replace(path)
            with np.load(path) as c:
                if (float(c["source_time"]), float(c["target_time"])) != (
                    ta,
                    tb,
                ) or not np.array_equal(c["valid"].ravel(), v):
                    raise ValueError(path)
                if not np.array_equal(c["visible"].ravel(), vis):
                    raise ValueError(path)
                hashes[path.name] = c["fingerprint"].tolist()
                rows.append(
                    dict(
                        sequence=seq,
                        source=i,
                        target=j,
                        source_time=ta,
                        target_time=tb,
                        points=v.sum(),
                        visible_points=vis.sum(),
                        fallback=bool(c["fallback"]),
                        **scores(c, frozen),
                    )
                )
            if a.smoke and len(rows) == 2:
                break
        if not rows:
            raise ValueError(seq)
        (dest / "fingerprints.json").write_text(
            json.dumps(hashes, sort_keys=True) + "\n"
        )
        temp = manifest.with_suffix(".partial.csv")
        with temp.open("w") as stream:
            w = csv.DictWriter(stream, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        temp.replace(manifest)
        print(seq, len(rows), flush=True)
        if a.smoke:
            return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--data", type=Path, default=Path("data/tum-fr3"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    with torch.inference_mode():
        run(p.parse_args())
