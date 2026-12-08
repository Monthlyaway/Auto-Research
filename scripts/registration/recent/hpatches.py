"""Cache modern matchers using their released image loaders and sampling conventions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import scenes, read_image, warp

MODELS = {
    "loma_b": ("LoMa", "ecc947d44ddc9d50387e887bbedc743d65ffac00"),
    "affine_loma_b": ("LoMa", "ecc947d44ddc9d50387e887bbedc743d65ffac00"),
    "romav2_precise": ("romav2", "95c9968145c8906b7b59383258e9f73b02853d89"),
}


def image_input(scene, frame, native):
    gray, transform = read_image(scene, frame)
    if native:
        path = scene / f"{frame}.ppm"
        h, w = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).shape
        return str(path), (h, w), transform
    # The LoMa path API applies distinct official detector/descriptor resizes.
    # Give that API exactly the pixels available to the older matchers.
    path = Path("outputs/hp_gray480") / scene.name / f"{frame}.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), gray):
            raise OSError(path)
    return str(path), gray.shape, np.eye(3)


def run(args):
    repo, revision = MODELS[args.matcher]
    sys.path.insert(0, str((Path("artifacts/recent") / repo / "source/src").resolve()))
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    if repo == "LoMa":
        from loma import AffineLoMaB, LoMa, LoMaB

        config = AffineLoMaB() if args.matcher == "affine_loma_b" else LoMaB()
        model = LoMa(config).eval()
    else:
        from romav2 import RoMaV2

        torch.set_float32_matmul_precision("highest")
        model = RoMaV2(RoMaV2.Cfg(setting="precise")).eval()
    name = args.matcher + ("_native" if args.native else "")
    root = Path("outputs/matches") / name / "cuda"
    root.mkdir(parents=True, exist_ok=True)
    spec = dict(
        model=name,
        split_protocol="registration-v1",
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        source=revision,
        loader="release path API",
        evidence="native RGB" if args.native else "short-side-480 grayscale PNG",
        scoring_coordinates="common short-side-480 OpenCV centers",
        correspondences=2048 if repo == "LoMa" else 4096,
    )
    meta = root / "run.json"
    if meta.exists() and json.loads(meta.read_text()) != spec:
        raise ValueError("Cache configuration mismatch")
    meta.write_text(json.dumps(spec, indent=2) + "\n")
    count = 0
    for scene in scenes(args.split):
        first = image_input(scene, 1, args.native)
        for frame in range(2, 7):
            path = root / scene.name / f"{frame}.npz"
            if not path.exists():
                second = image_input(scene, frame, args.native)
                path.parent.mkdir(parents=True, exist_ok=True)
                rng = int.from_bytes(
                    sha256(f"modern-hp/{scene.name}/{frame}".encode()).digest()[:4],
                    "big",
                )
                torch.manual_seed(rng)
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = perf_counter()
                extras = {}
                if args.matcher == "affine_loma_b":
                    apts, bpts, affine = model.match(
                        first[0], second[0], return_affine=True
                    )
                    # A is the derivative from original image A to original image B.
                    affine = (
                        second[2][:2, :2] @ affine @ np.linalg.inv(first[2][:2, :2])
                    )
                    if (
                        affine.shape != (len(apts), 2, 2)
                        or not np.isfinite(affine).all()
                    ):
                        raise ValueError(("Affine geometry", path))
                    extras["affine"] = affine
                elif args.matcher == "loma_b":
                    apts, bpts = model.match(first[0], second[0])
                else:
                    output = model.match(first[0], second[0])
                    sampled, overlap, prec_a, prec_b = model.sample(output, 4096)
                    apts, bpts = [
                        k.cpu().numpy()
                        for k in model.to_pixel_coordinates(
                            sampled, *first[1], *second[1]
                        )
                    ]
                    extras["overlap"] = overlap.cpu().numpy()
                    if prec_a is not None:
                        extras["precision_a_release"] = prec_a.cpu().float().numpy()
                        extras["precision_b_release"] = prec_b.cpu().float().numpy()
                    del output
                torch.cuda.synchronize()
                ms = (perf_counter() - start) * 1000
                # Both releases map the leftmost pixel center to 0.5.
                apts, bpts = warp(apts - 0.5, first[2]), warp(bpts - 0.5, second[2])
                if (
                    apts.shape != bpts.shape
                    or apts.ndim != 2
                    or apts.shape[1] != 2
                    or not np.isfinite([apts, bpts]).all()
                ):
                    raise ValueError(path)
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(
                    tmp,
                    pts0=apts,
                    pts1=bpts,
                    front_ms=ms,
                    peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                    **extras,
                )
                tmp.replace(path)
            count += 1
            if args.limit and count >= args.limit:
                print(f"Completed {count} pairs", flush=True)
                return
        print(scene.name, count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--matcher", choices=MODELS, required=True)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--native", action="store_true")
    with torch.inference_mode():
        run(p.parse_args())
