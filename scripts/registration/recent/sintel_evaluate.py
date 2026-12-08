"""Frozen camera-flow transfer under paired clean and final Sintel rendering."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from confirmation import basis_at, track_field, write_rows
from flow_baselines import predictor
from movi_transfer import blend_fields, load_model
from sintel_geometry import labels, paired_frames, render, support, SHAPE, X, Y, XY
from tum import fit_pose


def checkpoints(args):
    if args.model == "variants":
        return {
            "spatial-89": Path("outputs/movi-learn-v1/spatial-89/best.pt"),
            "triangle-89": Path("outputs/movi-triangle/triangle-89/best.pt"),
            "centered-89": Path("outputs/movi-centered/centered-89/best.pt"),
            "plane_mean_triangle-89": Path(
                "outputs/movi-plane-mean/plane_mean_triangle-89/best.pt"
            ),
        }
    return {p.parent.name: p for p in sorted(args.runs.glob("*/best.pt"))}


def estimator(args):
    if args.model in ("blend", "variants"):
        net = predictor("sea_uncertainty")
        cfg = json.loads(args.disagreement.read_text())
        w = json.loads(args.scalar.read_text())["weight"]
        models = {
            name: load_model(p.parent, "cuda") for name, p in checkpoints(args).items()
        }
        if args.model == "blend" and set(models) != {
            "scalar-23",
            "spatial-23",
            "spatial-47",
            "spatial-89",
        }:
            raise ValueError("Incomplete model set")

        def apply(imgs):
            fields, times, candidate_ms, _ = blend_fields(
                imgs, net, models, cfg, XY, X.shape, "cuda"
            )
            fields["exact_train_scalar"] = fields["dense"] + w * (
                fields["plane"] - fields["dense"]
            )
            times["exact_train_scalar"] = candidate_ms
            return {k: (v, times[k], False) for k, v in fields.items()}

    elif args.model == "da3":
        from tum_da3 import predictor as da3

        net = da3(XY, X, Y, fit_pose)

        def apply(imgs):
            return {label: (v, ms, fail) for label, v, ms, fail in net(imgs, None)}

    else:
        from camera import load, batch

        net, params = load("camflow")
        basis = basis_at(*SHAPE)

        def apply(imgs):
            torch.cuda.synchronize()
            start = perf_counter()
            result = net(batch(imgs, params.crop_size, "camflow"))
            field = result["flow_f"][0].cpu().numpy()[Y, X].reshape(-1, 2)
            base_ms = (perf_counter() - start) * 1000
            refined = track_field(imgs, result, basis)[0].numpy()[Y, X].reshape(-1, 2)
            return {
                "camflow": (field, base_ms, False),
                "camflow_tracks": (refined, (perf_counter() - start) * 1000, False),
            }

    return apply


def rows(args, seq, files, apply):
    for p in files[:2] if args.smoke else files:
        depth, ks, kt, tf, observed, mask, nxt = labels(args.data, p)
        truth = render(depth, ks, kt, tf, radial=args.depth == "range")
        valid = support(truth, mask)
        residual = np.linalg.norm(observed - truth, axis=1)
        masks = {
            "all": valid,
            "motion_residual_gt1": valid & (residual > 1),
            "motion_residual_le1": valid & (residual <= 1),
        }
        if valid.sum() == 0:
            raise ValueError(p)
        both = {}
        for view in ["clean", "final"]:
            folder = args.data / "images/training" / view / seq
            imgs = [cv2.imread(str(folder / (f + ".png"))) for f in (p.stem, nxt)]
            if any(im is None or im.shape[:2] != SHAPE for im in imgs):
                raise ValueError(folder)
            both[view] = apply(imgs)
            if args.model == "blend":
                both[view]["rendered_flow"] = (observed, 0.0, False)
        for name in both["clean"]:
            cf = both["clean"][name][0]
            ff = both["final"][name][0]
            render_diff = np.linalg.norm(cf - ff, axis=1)
            if not np.isfinite(render_diff[valid]).all():
                raise ValueError((seq, p, name))
            for view in both:
                field, ms, failed = both[view][name]
                e = np.linalg.norm(field - truth, axis=1)
                for group, m in masks.items():
                    yield dict(
                        sequence=seq,
                        source=p.stem,
                        target=nxt,
                        view=view,
                        method=name,
                        subset=group,
                        points=int(m.sum()),
                        epe=e[m].mean() if m.any() else "",
                        render_delta=render_diff[m].mean() if m.any() else "",
                        fallback=failed,
                        ms=ms,
                    )


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    hashes = (
        {
            name: sha256(p.read_bytes()).hexdigest()
            for name, p in checkpoints(args).items()
        }
        if args.model in ("blend", "variants")
        else {}
    )
    cfg = dict(
        family=args.model,
        depth=args.depth,
        smoke=args.smoke,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        weights=hashes,
        code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        manifests={
            s: json.loads((args.data / s / "manifest.json").read_text())
            for s in ("images", "geometry", "flow")
        },
    )
    meta = args.output / "config.json"
    if meta.exists() and json.loads(meta.read_text()) != cfg:
        raise ValueError(meta)
    meta.write_text(json.dumps(cfg, indent=2) + "\n")
    apply = estimator(args)
    for seq, frames in paired_frames(args.data):
        out = args.output / (seq + ".csv")
        if not out.exists():
            write_rows(out, rows(args, seq, frames, apply))
        print(args.model, seq, flush=True)
        if args.smoke:
            return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model", choices=["blend", "variants", "camflow", "da3"], required=True
    )
    p.add_argument("--depth", choices=["z", "range"], required=True)
    p.add_argument("--data", type=Path, default=Path("data/sintel"))
    p.add_argument("--runs", type=Path, default=Path("outputs/movi-learn-v1"))
    p.add_argument(
        "--disagreement", type=Path, default=Path("results/movi_disagreement/fit.json")
    )
    p.add_argument(
        "--scalar", type=Path, default=Path("results/movi_blend/global.json")
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    with torch.inference_mode():
        run(a)
