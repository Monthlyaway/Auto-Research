"""Apply frozen MOVi-E blend checkpoints to real TUM without target-domain fitting."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from confirmation import write_rows
from flow_baselines import predictor
from selection_dev import estimates
from movi_disagreement import controls
from movi_learn import Blend
from movi_learn_cache import feature_maps
from tum import evaluation_pairs, SPLITS, PIXELS, X


def load_model(run, device):
    state = torch.load(run / "best.pt", weights_only=True, map_location="cpu")
    m = Blend(state["mode"])
    m.load_state_dict(state["model"], strict=True)
    return m.to(device).eval()


def blend_fields(images, flow, models, control_cfg, pixels, grid_shape, device):
    start = perf_counter()
    d, p, u = estimates(flow, images, pixels, device)
    candidate_ms = (perf_counter() - start) * 1000
    x = feature_maps(*images, d, p, u, pixels, grid_shape)
    x = torch.from_numpy(x)[None].to(device)
    dv, pv = [
        torch.from_numpy(f.reshape(*grid_shape, 2)).permute(2, 0, 1)[None].to(device)
        for f in (d, p)
    ]
    if device == "cuda":
        torch.cuda.synchronize()
    feature_ms = (perf_counter() - start) * 1000
    fields = {"dense": d, "plane": p, "half_blend": (d + p) / 2}
    timings = {k: candidate_ms for k in fields}
    tic = perf_counter()
    diff = p.astype(np.float64) - d
    weight_maps = controls(np.linalg.norm(diff, axis=1), control_cfg)
    for label, weight in weight_maps.items():
        fields[label] = d + weight[:, None] * diff
    control_ms = candidate_ms + (perf_counter() - tic) * 1000
    timings.update({label: control_ms for label in weight_maps})
    for label, model in models.items():
        start = perf_counter()
        fields[label] = (
            model(x, dv, pv)[0].permute(1, 2, 0).cpu().numpy().reshape(-1, 2)
        )
        timings[label] = feature_ms + (perf_counter() - start) * 1000
    return fields, timings, candidate_ms, feature_ms


def run(args):
    control_cfg = json.loads(args.disagreement.read_text())
    models = {p.name: load_model(p, args.device) for p in args.runs}
    flow = predictor("sea_uncertainty", args.device)

    def rows(name):
        path = args.data / ("rgbd_dataset_freiburg3_" + name)
        for tup in evaluation_pairs(path, gaps=(3,)):
            gap, i, j, t0, t1, paths, _, truth, valid, vis = tup
            imgs = [cv2.imread(str(p)) for p in paths]
            fields, timings, candidate_ms, feature_ms = blend_fields(
                imgs, flow, models, control_cfg, PIXELS, X.shape, args.device
            )
            for label, f in fields.items():
                err = np.linalg.norm(f - truth, axis=1)
                if not np.isfinite(err[valid]).all():
                    raise ValueError((name, i, j, label))
                yield dict(
                    sequence=name,
                    gap=gap,
                    source=i,
                    target=j,
                    source_time=t0,
                    target_time=t1,
                    method=label,
                    candidate_ms=candidate_ms,
                    feature_ms=feature_ms,
                    ms=timings[label],
                    points=valid.sum(),
                    visible_points=vis.sum(),
                    epe=err[valid].mean(),
                    visible_epe=err[vis].mean() if vis.any() else "",
                )
            if args.smoke:
                return

    args.output.mkdir(exist_ok=True, parents=True)
    for name in SPLITS[args.split]:
        dest = args.output / (name + ".csv")
        if not dest.exists():
            write_rows(dest, rows(name))
        print(args.split, name, flush=True)
        if args.smoke:
            return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", type=Path, required=True)
    p.add_argument(
        "--disagreement", type=Path, default=Path("results/movi_disagreement/fit.json")
    )
    p.add_argument("--data", type=Path, default=Path("data/tum-fr3"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=["dev", "test", "control"], required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    with torch.inference_mode():
        run(args)
