"""Measure geometry-candidate headroom and save disparity-centered training targets."""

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
from movi_camera import X, Y, XY, image
from movi_zero_oracle import errors, segment
from tum_relative_depth import estimate_disparity, fit
from ca_depth import WEIGHTS
from evaluate import robust
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


def disparity_candidate(points, flow, disparity, initial=None):
    if initial is None:
        initial = robust(points, points + flow, 1.0)
    if initial is None:
        initial = np.eye(3)
    support = np.ones(len(points), bool)
    field, fallback = fit(points, flow, disparity, support, initial)
    return field.astype(np.float32), fallback


def summarize(scene, data, anchor, flat, failed, ms):
    d, p, t = [data[k].astype(np.float64) for k in ("dense", "plane", "truth")]
    methods = {
        "dense_plane_segment": segment(d, p, t),
        "dense_disparity_segment": segment(d, anchor, t),
        "disparity": np.linalg.norm(anchor - t, axis=1),
        "flat": np.linalg.norm(flat - t, axis=1),
        "zero_triangle": errors(d, p, t)["triangle"],
        "flat_triangle": errors(d-flat, p-flat, t-flat)["triangle"],
        "disparity_triangle": errors(d-anchor, p-anchor, t-anchor)["triangle"],
    }
    for subset, mask in [("all", data["valid"]), ("tossed", data["valid"] & data["moving"]),
                         ("background", data["valid"] & data["background"])]:
        count = mask.sum((1, 2))
        for name, err in methods.items():
            if not np.isfinite(err[mask]).all():
                raise ValueError((scene, name))
            score = (err * mask).sum((1, 2)) / count.clip(min=1)
            yield dict(scene=scene, subset=subset, method=name, pairs=int((count > 0).sum()),
                       epe=score[count > 0].mean() if count.any() else "",
                       candidate_fallbacks=sum(failed), median_candidate_ms=np.median(ms))


def run(a):
    folder = a.output / a.split
    folder.mkdir(parents=True, exist_ok=True)
    stats = a.output / (a.split + "-oracle")
    stats.mkdir(exist_ok=True)
    original = a.cache / a.split
    expected = json.loads((original / "fingerprints.json").read_text())
    manifest = json.loads((a.data / (a.split + "-manifest.json")).read_text())
    cfg = dict(split=a.split, smoke=a.smoke, code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
               torch=str(torch.__version__), device=a.device,
               gpu=torch.cuda.get_device_name() if a.device == "cuda" else None,
               cache=json.loads((original / "config.json").read_text()),
               source_depth=str(WEIGHTS), representation="vectors relative to fitted source-disparity field")
    meta = folder / "config.json"
    if meta.exists() and json.loads(meta.read_text()) != cfg:
        raise ValueError(meta)
    meta.write_text(json.dumps(cfg, indent=2) + "\n")
    model = AutoModelForDepthEstimation.from_pretrained(WEIGHTS, local_files_only=True).to(a.device).eval()
    proc = AutoImageProcessor.from_pretrained(WEIGHTS, local_files_only=True, use_fast=False)
    seen = {}
    for item in manifest:
        path = a.data / Path(item["name"]).name
        for rec in example_loader(str(path), None, description=["video", "metadata/video_name"]):
            scene = rec["metadata/video_name"].decode()
            fingerprints = [sha256(image(rec, j, "video").tobytes()).hexdigest() for j in (0, 23)]
            if scene in seen or expected[scene] != fingerprints:
                raise ValueError(scene)
            seen[scene] = fingerprints
            target = folder / (scene + ".npz")
            summary = stats / (scene + ".csv")
            if target.exists() and summary.exists():
                continue
            with np.load(original / target.name) as raw:
                data = {k: raw[k] for k in raw.files}
            fields, flat, failed, ms = [], [], [], []
            for i, d in enumerate(data["dense"]):
                imgs = image(rec, 2*i, "video")
                d = d.transpose(1, 2, 0).reshape(-1, 2)
                tic = perf_counter()
                disparity = estimate_disparity(imgs, proc, model, a.device, Y, X)
                h = robust(XY, XY + d, 1.0)
                r, fail = disparity_candidate(XY, d, disparity, h)
                ms.append((perf_counter() - tic) * 1000)
                f, _ = disparity_candidate(XY, d, np.zeros_like(disparity), h)
                fields.append(r.T.reshape(2, *X.shape))
                flat.append(f.T.reshape(2, *X.shape))
                failed.append(fail)
            anchor = np.stack(fields)
            write_rows(summary, summarize(scene, data, anchor, np.stack(flat), failed, ms))
            for key in ["dense", "plane", "truth"]:
                data[key] = data[key] - anchor
            data["features"][:, :2] = np.arcsinh(data["dense"])
            tmp = target.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **data)
            tmp.replace(target)
            if a.smoke and len(seen) == 2:
                return
        print(a.split, len(seen), flush=True)
    if seen != expected:
        raise ValueError("Incomplete scene set")
    (folder/"fingerprints.json").write_text(json.dumps(seen, sort_keys=True) + "\n")
    (folder/"scenes.json").write_text(json.dumps(sorted(seen)) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/movi_e/256x256/1.0.0"))
    p.add_argument("--cache", type=Path, default=Path("outputs/movi-learn-cache-v1"))
    p.add_argument("--split", choices=["train", "validation", "test"], required=True)
    p.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    with torch.inference_mode():
        run(a)
