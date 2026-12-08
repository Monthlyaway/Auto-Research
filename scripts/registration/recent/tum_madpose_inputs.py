"""Cache metric depths and frozen RGB correspondence inputs for MADPose on TUM."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from flow_baselines import predictor
from tum import PIXELS, X, Y, SPLITS, evaluation_pairs


def depth_map(image, processor, net, device):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    inp = processor(images=rgb, return_tensors="pt").pixel_values.to(device)
    depth = net(pixel_values=inp).predicted_depth[:, None]
    full = torch.nn.functional.interpolate(
        depth, size=image.shape[:2], mode="bicubic", align_corners=False
    )
    result = full[0, 0].float().cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Invalid metric depth")
    return result


def run(a):
    root = Path(f"checkpoints/depth-anything-v2-indoor-{a.size}")
    model = (
        AutoModelForDepthEstimation.from_pretrained(root, local_files_only=True)
        .to(a.device)
        .eval()
    )
    processor = AutoImageProcessor.from_pretrained(
        root, use_fast=False, local_files_only=True
    )
    sea = predictor("sea_native", a.device)
    sys.path.insert(0, str(Path("artifacts/upstream/lightglue").resolve()))
    from lightglue import LightGlue, SuperPoint

    extractor = SuperPoint(max_num_keypoints=2048).to(a.device).eval()
    matcher = LightGlue(features="superpoint").to(a.device).eval()
    cfg = dict(
        size=a.size,
        device=a.device,
        smoke=a.smoke,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name() if a.device == "cuda" else None,
        weights=sha256((root / "model.safetensors").read_bytes()).hexdigest(),
        code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        grid="8px offset 4",
        depth_sample="nearest",
        extractor="SP2048 + LG native image",
    )
    a.output.mkdir(parents=True, exist_ok=True)
    meta = a.output / "config.json"
    if meta.exists() and json.loads(meta.read_text()) != cfg:
        raise ValueError(meta)
    meta.write_text(json.dumps(cfg, indent=2) + "\n")
    for seq in SPLITS[a.split]:
        dest = a.output / seq
        dest.mkdir(exist_ok=True)
        frames = []
        for _, i, j, t0, t1, files, _, _, _, _ in evaluation_pairs(
            a.data / ("rgbd_dataset_freiburg3_" + seq), gaps=(3,)
        ):
            frames.append([i, j])
            target = dest / f"{i}-{j}.npz"
            if target.exists():
                continue
            images = [cv2.imread(str(f)) for f in files]
            tic = perf_counter()
            depths = [depth_map(im, processor, model, a.device) for im in images]
            depth_ms = (perf_counter() - tic) * 1000
            tic = perf_counter()
            rgb = [
                torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                .permute(2, 0, 1)[None]
                .to(a.device)
                for im in images
            ]
            flow = sea(*rgb)[0].permute(1, 2, 0).cpu().numpy()[Y, X].reshape(-1, 2)
            sea_ms = (perf_counter() - tic) * 1000
            tic = perf_counter()
            feat = [extractor.extract(im.float() / 255, resize=None) for im in rgb]
            ids = matcher({"image0": feat[0], "image1": feat[1]})["matches"][0]
            lg = [
                f["keypoints"][0, ids[:, n]].cpu().numpy() for n, f in enumerate(feat)
            ]
            lg_ms = (perf_counter() - tic) * 1000
            ds = dict(
                source=i,
                target=j,
                source_time=t0,
                target_time=t1,
                depth_grid=depths[0][Y, X].ravel(),
                mins=[d.min() for d in depths],
                depth_ms=depth_ms,
                sea_ms=sea_ms,
                lg_ms=lg_ms,
            )
            for name, (p, q) in [("sea", (PIXELS, PIXELS + flow)), ("lg", lg)]:
                keep = (
                    (p >= 0) & (p <= [639, 479]) & (q >= 0) & (q <= [639, 479])
                ).all(1)
                for n, xy in enumerate((p[keep], q[keep])):
                    x, y = np.rint(xy).astype(int).T
                    ds[f"{name}_xy{n}"] = xy
                    ds[f"{name}_z{n}"] = depths[n][y, x]
            tmp = target.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **ds)
            tmp.replace(target)
            if a.smoke:
                return
        if not frames:
            raise ValueError(seq)
        done = dest / "pairs.json"
        done.write_text(json.dumps(frames) + "\n")
        print(seq, len(frames), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/tum-fr3"))
    p.add_argument("--size", choices=["small", "large"], required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    with torch.inference_mode():
        run(a)
