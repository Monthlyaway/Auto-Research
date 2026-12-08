"""Cache match coordinates for paired evaluations on identical front-end outputs."""
import argparse
import os
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

from common import read_image, scenes


def run(args):
    os.environ.setdefault("TORCH_HOME", str(Path("checkpoints").resolve()))
    sys.path.insert(0, str(Path("artifacts/upstream/lightglue").resolve()))
    sys.path.insert(0, str(Path("artifacts/upstream/xfeat").resolve()))
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    if args.matcher == "lightglue":
        from lightglue import LightGlue, SuperPoint
        extractor = SuperPoint(max_num_keypoints=1024).eval().to(args.device)
        matcher = LightGlue(features="superpoint").eval().to(args.device)
    else:
        from modules.xfeat import XFeat
        matcher = XFeat(top_k=4096)
        matcher.dev = torch.device(args.device)
        matcher.to(args.device)

    def tensor(image):
        return torch.from_numpy(image).to(args.device, dtype=torch.float32)[None, None] / 255

    def extract(image):
        inp = tensor(image)
        if args.matcher == "lightglue":
            return extractor.extract(inp, resize=None)
        return matcher.detectAndCompute(inp)[0]

    def sync():
        if args.device == "cuda":
            torch.cuda.synchronize()

    root = Path("outputs/matches") / args.matcher / args.device
    print(f"{args.matcher} on {args.device}, {args.split}, {args.threads} threads", flush=True)
    for scene in scenes(args.split):
        out = root / scene.name
        out.mkdir(parents=True, exist_ok=True)
        missing = [i for i in range(2, 7) if not (out / f"{i}.npz").exists()]
        if not missing:
            continue
        image0 = read_image(scene, 1)[0]
        sync()
        start = perf_counter()
        feat0 = extract(image0)
        sync()
        ref_ms = (perf_counter() - start) * 1000
        for i in missing:
            image1 = read_image(scene, i)[0]
            sync()
            start = perf_counter()
            feat1 = extract(image1)
            if args.matcher == "lightglue":
                indices = matcher({"image0": feat0, "image1": feat1})["matches"][0]
                pts0 = feat0["keypoints"][0, indices[:, 0]]
                pts1 = feat1["keypoints"][0, indices[:, 1]]
            else:
                idx0, idx1 = matcher.match(feat0["descriptors"], feat1["descriptors"])
                pts0 = feat0["keypoints"][idx0]
                pts1 = feat1["keypoints"][idx1]
            pts0, pts1 = pts0.cpu().numpy(), pts1.cpu().numpy()
            sync()
            pair_ms = (perf_counter() - start) * 1000 + ref_ms
            tmp = out / f"{i}.tmp.npz"
            np.savez_compressed(tmp, pts0=pts0, pts1=pts1, front_ms=pair_ms)
            tmp.replace(out / f"{i}.npz")
        print(scene.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--matcher", choices=["xfeat", "lightglue"], required=True)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--threads", type=int, default=4)
    with torch.inference_mode():
        run(p.parse_args())
