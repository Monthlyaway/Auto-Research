"""Run released models on identical CA-Homo inputs or official GHOF-Cam samples."""

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ca_data import frames, selected

SOURCE = Path("artifacts/recent")
DATA = Path("data/modern")
MODELS = {
    "camflow": ("CamFlow-Code", "params.json", "ckpt.pth"),
    "dmhomo": ("DMHomo", "HEM/experiments/stage2/params.json", "HEM.pth"),
    "realsh": ("RealSH", "experiments/Base/params.json", "checkpoint.pth"),
}


def load(name):
    repo, config, weights = MODELS[name]
    src = SOURCE / repo / "source"
    checkpoint = DATA / name / weights
    cfg = json.loads(
        ((DATA / name / config) if name == "camflow" else (src / config)).read_text()
    )
    cfg.update(cuda=True, model_dir=str(DATA / name), basis_dir=str(DATA / name) + "/")
    params = SimpleNamespace(**cfg)
    sys.path.insert(0, str(src.resolve()))
    if name == "dmhomo":
        from HEM.model.net import fetch_net
    else:
        from model.net import fetch_net
    torch.manual_seed(230)
    model = fetch_net(params).cuda().eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    state = {
        k.removeprefix("module.").removeprefix("model."): v for k, v in state.items()
    }
    model.load_state_dict(state, strict=True)
    return model, params


def batch(imgs, shape, name):
    gray = np.stack(
        [
            (
                (im - np.array([118.93, 113.97, 102.60]))
                / np.array([69.85, 68.81, 72.45])
            ).mean(axis=2)
            for im in imgs
        ]
    )
    full = torch.tensor(gray, dtype=torch.float32, device="cuda")[None]
    h, w = shape
    if name == "realsh":
        x, y = 32, 20
        corners = [x, y, x, y + h - 1, x + w - 1, y + h - 1, x + w - 1, y]
        return dict(
            imgs_gray_full=full,
            imgs_gray_patch=full[:, :, y : y + h, x : x + w],
            h4pt=torch.tensor([corners], device="cuda", dtype=torch.float32),
        )
    patches = np.stack([cv2.resize(g, (w, h)) for g in gray])
    rgb = (
        torch.tensor(np.concatenate(imgs, axis=-1), device="cuda")
        .permute(2, 0, 1)[None]
        .float()
        / 255
    )
    return dict(
        imgs_gray_full=full,
        imgs_gray_patch=torch.tensor(patches, device="cuda", dtype=torch.float32)[None],
        imgs_rgb_full=rgb,
        ganhomo_mask=torch.ones_like(rgb),
    )


def point_errors(name, points, output):
    p, q = points[:, 0], points[:, 1]
    if name == "realsh":
        # The release uses Homo_b for source to destination in ComputeErrH_v2.
        def transf(x, k):
            return cv2.perspectiveTransform(
                x[None].astype(np.float64),
                output[k][0].cpu().numpy().astype(np.float64),
            )[0]

        pred, back = transf(p, "Homo_b"), transf(q, "Homo_f")
    else:
        f, b = [output[k][0].cpu().numpy() for k in ("flow_f", "flow_b")]
        pred = p + f[p[:, 1].astype(int), p[:, 0].astype(int)]
        back = q + b[q[:, 1].astype(int), q[:, 0].astype(int)]
    directed = np.linalg.norm(pred - q, axis=1)
    return directed.mean(), np.minimum(
        directed, np.linalg.norm(back - p, axis=1)
    ).mean()


def ca(model, params, args):
    expected = 0
    for split in ["dev", "test"]:
        for group, video, paths in selected(split, 0):
            labels = [np.load(p, allow_pickle=True).item() for p in paths]
            folder = frames(
                video, {ann[k] for ann in labels for k in ["path1", "path2"]}
            )
            for idx, (path, ann) in enumerate(zip(paths, labels)):
                imgs = [
                    cv2.resize(cv2.imread(str(folder / ann[k])), (640, 360))
                    for k in ("path1", "path2")
                ]
                torch.cuda.synchronize()
                start = perf_counter()
                output = model(batch(imgs, params.crop_size, args.model))
                torch.cuda.synchronize()
                ms = (perf_counter() - start) * 1000
                points = np.asarray(ann["matche_pts"][:6])
                directed, bidir = point_errors(args.model, points, output)
                yield dict(
                    group=group,
                    video=video,
                    pair=path.stem,
                    split=split,
                    development_300=split == "dev" and idx < 30,
                    method=args.model,
                    error_px=directed,
                    min_direction_px=bidir,
                    ms=ms,
                )
                expected += 1
                if args.limit and expected >= args.limit:
                    return
            print(group, video, len(paths), flush=True)
    if expected != 4200:
        raise ValueError(f"Incomplete CA evaluation {expected}")


def ghof(model, params, args):
    if args.model != "camflow":
        raise ValueError("GHOF release evaluator requires CamFlow")
    from dataset.data_loader import GhofBMK
    from evaluators import GHOFEvaluator

    ds = GhofBMK(params, phase="test")
    if len(ds) != 254:
        raise ValueError("Expected 254 benchmark examples")
    for i in range(len(ds) if args.limit is None else min(args.limit, len(ds))):
        sample = ds[i]
        inputs = {
            k: sample[k][None].cuda()
            for k in (
                "imgs_gray_full",
                "imgs_gray_patch",
                "imgs_rgb_full",
                "ganhomo_mask",
            )
        }
        targets = {k: sample[k][None].cuda() for k in ("gt_flow", "homo_field", "mask")}
        torch.cuda.synchronize()
        start = perf_counter()
        out = model(inputs)
        torch.cuda.synchronize()
        ms = (perf_counter() - start) * 1000
        epe, pme = GHOFEvaluator.compute_test_metrics(None, targets, out)
        yield dict(
            sample=i,
            category=sample["video_names"],
            epe=epe.item(),
            pme=pme.item(),
            mask_fraction=targets["mask"].float().mean().item(),
            ms=ms,
        )


def main(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    model, params = load(args.model)
    path = Path(args.output)
    tmp = path.with_suffix(".partial.csv")
    with tmp.open("w") as f:
        writer = None
        for row in (ca if args.dataset == "ca" else ghof)(model, params, args):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
    tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--dataset", choices=["ca", "ghof"], required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--output", required=True)
    with torch.inference_mode():
        main(p.parse_args())
