"""Cache RGB-only predictor outputs separately from Kubric camera displacement targets."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from tfrecord.reader import example_loader

from flow_baselines import predictor
from selection_dev import estimates
from movi_camera import example, image, FIELDS, XY, X


def feature_maps(a, b, dense, plane, uncertainty, xy, shape):
    h, w = a.shape[:2]
    dense, plane = [f.reshape(*shape, 2) for f in (dense, plane)]
    gray = [
        cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255 for im in (a, b)
    ]
    x, y = xy.astype(int).T
    src = gray[0][y, x].reshape(shape)
    gx = cv2.Sobel(gray[0], cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray[0], cv2.CV_32F, 0, 1, ksize=3)
    channels = [
        *np.moveaxis(np.arcsinh(dense), -1, 0),
        *np.moveaxis(np.arcsinh(dense - plane), -1, 0),
        uncertainty.reshape(shape),
        src,
        gx[y, x].reshape(shape),
        gy[y, x].reshape(shape),
    ]
    for f in (dense, plane):
        uv = xy.reshape(*shape, 2) + f
        warped = cv2.remap(
            gray[1],
            uv.astype(np.float32),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        channels.append(np.abs(src - warped))
    channels.extend([(x / (w - 1)).reshape(shape), (y / (h - 1)).reshape(shape)])
    return np.stack(channels).astype(np.float32)


def run(args):
    manifest = json.loads((args.data / (args.split + "-manifest.json")).read_text())
    if len(manifest) != {"train": 32, "validation": 64, "test": 256}[args.split]:
        raise ValueError("Incomplete MOVi-E partition")
    dest = args.output / args.split
    dest.mkdir(parents=True, exist_ok=True)
    config = dict(
        split=args.split,
        manifest_sha=sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        device=args.device,
        torch=str(torch.__version__),
        grid="4px offset 2",
        smoke=args.smoke,
        sea_sha="cb8cfbf14c5e0f6734b64add383708b7ff68cc6089a0007c67165d4761346102",
        cache_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    meta = dest / "config.json"
    if meta.exists() and json.loads(meta.read_text()) != config:
        raise ValueError(meta)
    meta.write_text(json.dumps(config, indent=2) + "\n")
    net = predictor("sea_uncertainty", args.device)
    seen = {}
    for s, item in enumerate(manifest):
        path = args.data / Path(item["name"]).name
        for record in example_loader(str(path), None, description=FIELDS):
            scene = record["metadata/video_name"].decode()
            if scene in seen:
                raise ValueError(("Repeated scene", scene))
            seen[scene] = [
                sha256(image(record, k, "video").tobytes()).hexdigest() for k in (0, 23)
            ]
            out = dest / (scene + ".npz")
            if not out.exists():
                data = {
                    k: []
                    for k in (
                        "features",
                        "dense",
                        "plane",
                        "truth",
                        "valid",
                        "moving",
                        "background",
                    )
                }
                for i, j, truth, valid, _, moving, bg, _ in example(record):
                    a, b = [image(record, k, "video") for k in (i, j)]
                    d, p, u = estimates(net, [a, b], XY, args.device)
                    inp = feature_maps(a, b, d, p, u, XY, X.shape)
                    data["features"].append(inp.astype(np.float16))
                    for k, v in [("dense", d), ("plane", p), ("truth", truth)]:
                        data[k].append(
                            v.reshape(*X.shape, 2).transpose(2, 0, 1).astype(np.float32)
                        )
                    for k, v in [
                        ("valid", valid),
                        ("moving", moving),
                        ("background", bg),
                    ]:
                        data[k].append(v.reshape(X.shape))
                tmp = out.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **{k: np.stack(v) for k, v in data.items()})
                tmp.replace(out)
            if args.smoke and len(seen) == 2:
                return
        print(args.split, s + 1, len(manifest), len(seen), flush=True)
    if (
        args.split != "train"
        and len(seen) != {"validation": 250, "test": 999}[args.split]
    ):
        raise ValueError(len(seen))
    (dest / "fingerprints.json").write_text(json.dumps(seen, sort_keys=True) + "\n")
    (dest / "scenes.json").write_text(json.dumps(sorted(seen)) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/movi_e/256x256/1.0.0"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=["train", "validation", "test"], required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    with torch.inference_mode():
        run(args)
