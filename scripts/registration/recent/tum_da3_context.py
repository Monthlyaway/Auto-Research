"""Compare pair-only DA3 geometry with nearby views at fixed output endpoints."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from confirmation import write_rows
from flow_baselines import predictor
from tum import PIXELS, SPLITS, X, Y, evaluation_pairs, fit_pose
from tum_da3 import load_geometry, paired_points


def solve(images, net, processor, flow):
    start = perf_counter()
    inputs, _, _ = processor(images, num_workers=1, process_res=504)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = net(inputs[None].cuda(), use_ray_pose=False)
    # DA3 restores input order after its internal reference-view selection.
    # Only the first two views are the source and target being scored.
    pair = {k: pred[k][:, :2] for k in ("depth", "intrinsics", "extrinsics")}
    xyz, intr, target = paired_points(pair, PIXELS, X, Y, images[0].shape[1::-1])
    uv = target @ intr[1].T
    direct = uv[:, :2] / uv[:, 2:].clip(min=1e-8) - PIXELS
    da3_ms = 1000 * (perf_counter() - start)
    start = perf_counter()
    refit, fail = fit_pose(xyz, flow, intr[1], xyz[:, 2] > 1e-6, pixels=PIXELS)
    return direct, refit, fail, da3_ms, 1000 * (perf_counter() - start), uv[:, 2] <= 0


def rows(folder, seq, net, proc, sea, smoke):
    metadata = np.loadtxt(folder / "rgb.txt", dtype=str)
    for n, (_, i, j, t0, t1, _, _, truth, valid, visible) in enumerate(
        evaluation_pairs(folder, gaps=(3,))
    ):
        extra = np.clip([i-9, i-3, j+3, j+9], 0, len(metadata)-1).tolist()
        groups = {"two": [i, j], "repeat": [i, j, i, i, j, j],
                  "neighbors": [i, j, *extra]}
        images = {k: cv2.cvtColor(cv2.imread(str(folder / metadata[k, 1])), cv2.COLOR_BGR2RGB)
                  for k in sorted({i, j, *extra})}
        start = perf_counter()
        a, b = [torch.from_numpy(images[k]).permute(2, 0, 1)[None].cuda() for k in [i, j]]
        flow = sea(a, b)[0].permute(1, 2, 0).cpu().numpy()[Y, X].reshape(-1, 2)
        flow_ms = 1000 * (perf_counter()-start)
        for name in np.random.default_rng([23, i]).permutation(list(groups)):
            idx = groups[name]
            direct, refit, fail, da3_ms, fit_ms, behind = solve([images[k] for k in idx], net, proc, flow)
            for kind, field, ms, failed in [("direct", direct, da3_ms, False),
                                            ("pnp", refit, flow_ms + da3_ms + fit_ms, fail)]:
                err = np.linalg.norm(field - truth, axis=1)
                if not np.isfinite(err[valid]).all():
                    raise ValueError((seq, i, name, kind))
                yield dict(sequence=seq, source=i, target=j, source_time=t0, target_time=t1,
                           method=name+"_"+kind, points=valid.sum(), visible_points=visible.sum(),
                           epe=err[valid].mean(), visible_epe=err[visible].mean() if visible.any() else "",
                           fallback=failed, direct_behind=(valid & behind).sum(),
                           inputs=" ".join(map(str, idx)), unique_images=len(set(idx)),
                           da3_ms=da3_ms, sea_ms=flow_ms, pnp_ms=fit_ms, method_ms=ms)
        if smoke and n == 1:
            return


def run(a):
    net, proc = load_geometry()
    sea = predictor("sea_native")
    a.output.mkdir(parents=True, exist_ok=True)
    cfg = dict(torch=str(torch.__version__), hardware=torch.cuda.get_device_name(), smoke=a.smoke,
               split=a.split, strategy="release default saddle_balanced", ordered_scored_endpoints=[0,1],
               extra=["i-9", "i-3", "j+3", "j+9"], resize=504, gap=3, stride=4,
               weights_sha=sha256(Path("checkpoints/da3-large-1.1/model.safetensors").read_bytes()).hexdigest(),
               script_sha=sha256(Path(__file__).read_bytes()).hexdigest())
    meta = a.output / "config.json"
    if meta.exists() and json.loads(meta.read_text()) != cfg:
        raise ValueError(meta)
    meta.write_text(json.dumps(cfg, indent=2) + "\n")
    for seq in SPLITS[a.split]:
        dest = a.output / (seq + ".csv")
        if not dest.exists():
            write_rows(dest, rows(a.data / ("rgbd_dataset_freiburg3_"+seq), seq, net, proc, sea, a.smoke))
        print(seq, flush=True)
        if a.smoke:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/tum-fr3"))
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark = False
    with torch.inference_mode():
        run(p.parse_args())
