"""Time the two foreground-motion pipelines from decoded BGR to the same CPU grid."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from tfrecord.reader import example_loader

from camera import batch, load
from camflow_basis_oracle import basis_grid
from confirmation import write_rows
from flow_baselines import predictor
from movi_camera import X, Y, XY, FIELDS, example, image
from movi_camflow_train import predict
from movi_gray_cache import gray
from movi_learn_cache import feature_maps
from movi_transfer import load_model
from selection_dev import estimates


def run(a):
    root = Path("data/movi_e/256x256/1.0.0")
    manifest = root / "validation-manifest.json"
    dest = a.output
    dest.mkdir(parents=True, exist_ok=True)
    cam_ck = Path("outputs/movi-camflow-matched/best.pt")
    triangle_ck = Path("outputs/movi-triangle/triangle-89/best.pt")
    cfg = dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        smoke=a.smoke,
        manifest=sha256(manifest.read_bytes()).hexdigest(),
        weights={
            str(p): sha256(p.read_bytes()).hexdigest() for p in (cam_ck, triangle_ck)
        },
        code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        boundary="decoded BGR arrays to 4096 2D vectors on CPU, synchronized, batch one",
        warmup_pairs=8,
        order_seed=2309,
    )
    config = dest / "config.json"
    if config.exists() and json.loads(config.read_text()) != cfg:
        raise ValueError(config)
    config.write_text(json.dumps(cfg, indent=2) + "\n")
    flow = predictor("sea_uncertainty")
    model = load_model(triangle_ck.parent, "cuda")
    cam, params = load("camflow")
    cam.h_net.load_state_dict(
        torch.load(cam_ck, weights_only=True, map_location="cpu")["model"]
    )
    basis = torch.tensor(
        basis_grid(Path("data/modern/camflow/basis_24.pt"), (256, 256), Y, X),
        dtype=torch.float32,
        device="cuda",
    )

    def sea(images):
        d, p, u = estimates(flow, images, XY, "cuda")
        features = feature_maps(*images, d, p, u, XY, X.shape)[None].astype(np.float16)
        dt, pt = [torch.from_numpy(f.T.reshape(1, 2, *X.shape)).cuda() for f in (d, p)]
        return (
            model(torch.from_numpy(features).cuda(), dt, pt)[0]
            .permute(1, 2, 0)
            .cpu()
            .numpy()
            .reshape(-1, 2)
        )

    def cam_fast(images):
        patch = np.stack(
            [cv2.resize(gray(im), (576, 320)).astype(np.float32) for im in images]
        )
        return (
            predict(cam, basis, torch.from_numpy(patch[None]).cuda())[0].cpu().numpy()
        )

    def cam_full(images):
        full = cam(batch(images, params.crop_size, "camflow"))["flow_f"][0]
        return full[Y, X].reshape(-1, 2).cpu().numpy()

    methods = {
        "camflow_forward": cam_fast,
        "camflow_release_api": cam_full,
        "sea_triangle": sea,
    }
    first = True
    seen = set()
    for part in json.loads(manifest.read_text()):
        for record in example_loader(
            str(root / Path(part["name"]).name), None, description=FIELDS
        ):
            scene = record["metadata/video_name"].decode()
            if scene in seen:
                raise ValueError(scene)
            seen.add(scene)
            out = dest / (scene + ".csv")
            if out.exists():
                continue

            def rows():
                nonlocal first
                for i, j, target, valid, *_ in example(record):
                    images = [image(record, t, "video") for t in (i, j)]
                    if first:
                        for _ in range(cfg["warmup_pairs"]):
                            for execute in methods.values():
                                execute(images)
                        first = False
                    order = np.random.default_rng(
                        [cfg["order_seed"], int(scene), i]
                    ).permutation(list(methods))
                    outputs, elapsed = {}, {}
                    for method in order:
                        torch.cuda.synchronize()
                        start = perf_counter()
                        outputs[method] = methods[method](images)
                        torch.cuda.synchronize()
                        elapsed[method] = (perf_counter() - start) * 1000
                    delta = np.abs(
                        outputs["camflow_forward"] - outputs["camflow_release_api"]
                    ).max()
                    if delta > 0.002 or not all(
                        np.isfinite(field).all() for field in outputs.values()
                    ):
                        raise ValueError((scene, i, delta))
                    for idx, method in enumerate(order):
                        yield dict(
                            scene=scene,
                            source=i,
                            target=j,
                            method=method,
                            order=idx,
                            epe=np.linalg.norm(
                                outputs[method][valid] - target[valid], axis=1
                            ).mean(),
                            ms=elapsed[method],
                            camflow_max_diff=delta,
                        )
                    if a.smoke:
                        return

            write_rows(out, rows())
            if a.smoke:
                return
        print(len(seen), flush=True)
    if len(seen) != 250:
        raise ValueError(len(seen))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    with torch.inference_mode():
        run(args)
