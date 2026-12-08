"""Measure the released CamFlow+ translation subspace with shared depth and flow."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from flow_baselines import predictor
from camflow_basis_oracle import basis_grid, solve
from confirmation import write_rows
from fit_camflow_basis import Subspace
from selection_dev import estimates
from tum import K, PIXELS, SPLITS, X, Y, evaluation_pairs
from tum_madpose_inputs import depth_map
from tum_relative_depth import fit
from evaluate import robust

UPSTREAM = Path("artifacts/recent/CamFlowPlus/source")
sys.path.insert(0, str(UPSTREAM.resolve()))
from model.net import CamFlow_Depth

SIZE = (320, 576)
SCALE = torch.tensor([640 / SIZE[1], 480 / SIZE[0]], dtype=torch.float64)
BASES = Path("data/modern/camflow/basis_24.pt")


class Translation:
    # These two release methods have no learned parameters.
    generate = CamFlow_Depth.generate_translation_bases
    _generate_xyz_bases = CamFlow_Depth._generate_xyz_bases
    params = SimpleNamespace(translation_scale=0.0001)

    def __call__(self, z):
        camera = torch.tensor(K, device="cuda", dtype=torch.float32)
        camera[0] *= SIZE[1] / 640
        camera[1] *= SIZE[0] / 480
        raw = self.generate(torch.from_numpy(z)[None].cuda(), camera, *SIZE)
        fields = raw.reshape(12, 2, *SIZE)
        scaled = fields * SCALE.to(fields)[None, :, None, None]
        full = F.interpolate(
            scaled, size=(480, 640), mode="bilinear", align_corners=True
        )
        return full[:, :, Y.ravel(), X.ravel()].permute(2, 1, 0).double().cpu().numpy()


def run(a):
    root = Path("checkpoints/depth-anything-v2-indoor-large")
    proc = AutoImageProcessor.from_pretrained(
        root, local_files_only=True, use_fast=False
    )
    depth = (
        AutoModelForDepthEstimation.from_pretrained(root, local_files_only=True)
        .cuda()
        .eval()
    )
    sea = predictor("sea_uncertainty")
    translation = Translation()
    physical = basis_grid(BASES, (480, 640), Y, X)[:, :, :8]
    output = a.output
    output.mkdir(exist_ok=True, parents=True)
    cfg = dict(
        split=a.split,
        smoke=a.smoke,
        gpu=torch.cuda.get_device_name(),
        depth=root.name,
        torch=str(torch.__version__),
        basis_sha=sha256(BASES.read_bytes()).hexdigest(),
        source_sha=sha256((UPSTREAM / "model/net.py").read_bytes()).hexdigest(),
        code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        translation_scale=translation.params.translation_scale,
        grid=list(SIZE),
    )
    meta = output / "config.json"
    if meta.exists() and json.loads(meta.read_text()) != cfg:
        raise ValueError(meta)
    meta.write_text(json.dumps(cfg, indent=2) + "\n")
    for seq in SPLITS[a.split]:
        folder = a.data / ("rgbd_dataset_freiburg3_" + seq)

        def rows():
            for _, i, j, ta, tb, files, _, truth, v, vis in evaluation_pairs(
                folder, gaps=(3,)
            ):
                imgs = [cv2.imread(str(path)) for path in files]
                tic = perf_counter()
                d, p, _ = estimates(sea, imgs, PIXELS, "cuda")
                flow_ms = (perf_counter() - tic) * 1000
                tic = perf_counter()
                z = depth_map(imgs[0], proc, depth, "cuda")
                z_ms = (perf_counter() - tic) * 1000
                if z.min() <= 0:
                    raise ValueError("Nonpositive input depth")
                tic = perf_counter()
                trans = translation(z)
                basis_ms = (perf_counter() - tic) * 1000
                tic = perf_counter()
                h = robust(PIXELS, PIXELS + d, 1.0)
                proj, fail = fit(
                    PIXELS,
                    d,
                    1 / z[Y, X].ravel(),
                    np.ones(len(X.ravel()), bool),
                    np.eye(3) if h is None else h,
                )
                proj_ms = (perf_counter() - tic) * 1000
                base = dict(
                    sequence=seq,
                    source=i,
                    target=j,
                    source_time=ta,
                    target_time=tb,
                    points=int(v.sum()),
                    visible_points=int(vis.sum()),
                    flow_ms=flow_ms,
                    depth_ms=z_ms,
                    basis_ms=basis_ms,
                )

                def record(method, field, ms, fallback, bounds=None):
                    e = np.linalg.norm(field - truth, axis=1)
                    if not np.isfinite(e[v]).all():
                        raise ValueError((seq, i, method))
                    return dict(
                        **base,
                        method=method,
                        epe=e[v].mean(),
                        visible_epe=e[vis].mean() if vis.any() else "",
                        fit_ms=ms,
                        fallback=fallback,
                        oracle_lower=bounds["lower"] if bounds else "",
                        oracle_upper=bounds["upper"] if bounds else "",
                        rank=bounds["rank"] if bounds else "",
                    )

                yield record(
                    "inverse_metric_projective", proj, proj_ms, fail or h is None
                )
                for name, b in [
                    ("fixed8", physical),
                    ("sharp", np.concatenate([physical, trans[:, :, :3]], axis=2)),
                    ("pyramid", np.concatenate([physical, trans], axis=2)),
                ]:
                    tic = perf_counter()
                    f = Subspace(b).robust(d, p)
                    ms = (perf_counter() - tic) * 1000
                    bounds = solve(b[v], truth[v])
                    if (
                        bounds["lower"]
                        > np.linalg.norm(f[v] - truth[v], axis=1).mean() + 1e-5
                    ):
                        raise ValueError("Invalid oracle bound")
                    yield record(name, f, ms, False, bounds)
                if a.smoke:
                    return

        dest = output / (seq + ".csv")
        if not dest.exists():
            write_rows(dest, rows())
        print(seq, flush=True)
        if a.smoke:
            return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS, default="dev")
    p.add_argument("--data", default=Path("data/tum-fr3"), type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--smoke", action="store_true")
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    with torch.inference_mode():
        run(p.parse_args())
