"""Apply MOVi-E readout weights to full-resolution frozen GHOF-Cam candidate fields."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from flow_baselines import metrics, predictor, project
from ca_depth import WEIGHTS
from confirmation import write_rows
from evaluate import robust
from movi_learn_cache import feature_maps
from movi_transfer import load_model
from movi_zero_oracle import errors
from tum_relative_depth import fit, estimate_disparity


def readout(name, net, images, dense, plane, anchor, unc, gy, gx, coords):
    grid = (gy, gx)
    d, p, a = [arr[grid].reshape(-1, 2) for arr in (dense, plane, anchor)]
    features = feature_maps(
        *images, d, p, unc[grid], coords[grid].reshape(-1, 2), gx.shape
    )
    if name.startswith("disparity"):
        features[:2] = np.arcsinh((d - a).T.reshape(2, *gx.shape))
    inp = torch.from_numpy(features[None].astype(np.float16)).cuda()
    logits = net.weight(inp.float())
    if net.mode == "spatial":
        plane_w = logits.sigmoid()
        weights = torch.cat((1 - plane_w, plane_w), dim=1)
    else:
        weights = logits.softmax(1)
    weights = weights[0].permute(1, 2, 0).cpu().numpy()
    maps = ((coords - 4) / 8).astype(np.float32)
    w = cv2.remap(
        weights, maps, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    field = w[:, :, :1] * dense + w[:, :, 1:2] * plane
    if net.mode == "triangle":
        field += w[:, :, 2:] * anchor
    return field, (inp, d, p, a)


def run(args):
    cache = Path("outputs/movi-disparity-models")
    winner = (cache / "selected.txt").read_text().strip()
    paths = [
        Path("outputs/movi-learn-v1/spatial-89"),
        Path("outputs/movi-triangle/triangle-89"),
        cache / winner,
    ]
    a = args.output
    a.mkdir(exist_ok=True, parents=True)
    cfg = dict(
        code=sha256(Path(__file__).read_bytes()).hexdigest(),
        smoke=args.smoke,
        checkpoints={
            p.name: sha256((p / "best.pt").read_bytes()).hexdigest() for p in paths
        },
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        weights_interpolation="bilinear, grid (4,4) stride 8, replicate border",
    )
    meta = a / "config.json"
    if meta.exists() and json.loads(meta.read_text()) != cfg:
        raise ValueError(meta)
    meta.write_text(json.dumps(cfg, indent=2) + "\n")
    nets = {p.name: load_model(p, "cuda") for p in paths}
    sea = predictor("sea_uncertainty")
    model = (
        AutoModelForDepthEstimation.from_pretrained(WEIGHTS, local_files_only=True)
        .cuda()
        .eval()
    )
    proc = AutoImageProcessor.from_pretrained(
        WEIGHTS, local_files_only=True, use_fast=False
    )
    data = np.load("data/modern/camflow/GHOF-Cam.npy", allow_pickle=True)
    if len(data) != 254:
        raise ValueError(len(data))
    for i, item in enumerate(data[:2] if args.smoke else data):
        dest = a / f"{i:03d}.csv"
        if dest.exists():
            continue
        images = [item["img1"], item["img2"]]
        h, width = images[0].shape[:2]
        gy, gx = np.mgrid[4:h:8, 4:width:8]
        y, x = np.mgrid[:h, :width]
        coords = np.stack((x, y), -1)
        support = np.zeros((h, width), dtype=bool)
        support[gy, gx] = True
        tic = perf_counter()
        inp = [
            torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            .permute(2, 0, 1)[None]
            .cuda()
            for im in images
        ]
        flow, unc = sea(*inp)
        d = flow[0].permute(1, 2, 0).cpu().numpy()
        u = unc[0].cpu().numpy()
        dense_ms = (perf_counter() - tic) * 1000
        p = project(d)
        plane_ms = (perf_counter() - tic) * 1000
        disp = estimate_disparity(images[0], proc, model, "cuda", y, x)
        points = coords.reshape(-1, 2)
        grid = coords[gy, gx].reshape(-1, 2)
        initial = robust(grid, grid + d[gy, gx].reshape(-1, 2), 1.0)
        anchor, fail = fit(
            points,
            d.reshape(-1, 2),
            disp,
            support.ravel(),
            np.eye(3) if initial is None else initial,
        )
        anchor = anchor.reshape(h, width, 2).astype(np.float32)
        depth_ms = (perf_counter() - tic) * 1000
        candidates = {
            "dense": (d, dense_ms),
            "plane": (p, plane_ms),
            "disparity": (anchor, depth_ms),
        }
        for name, net in nets.items():
            start = perf_counter()
            third = anchor if name == winner else np.zeros_like(p)
            field, (inp_grid, dg, pg, ag) = readout(
                name, net, images, d, p, third, u, gy, gx, coords
            )
            cost = (depth_ms if name == winner else plane_ms) + (
                perf_counter() - start
            ) * 1000
            tensors = [
                torch.from_numpy(v.T.reshape(1, 2, *gx.shape)).cuda()
                for v in (dg - ag, pg - ag)
            ]
            direct = (
                net(inp_grid, *tensors)[0].permute(1, 2, 0).cpu().numpy().reshape(-1, 2)
                + ag
            )
            np.testing.assert_allclose(
                field[gy, gx].reshape(-1, 2), direct, rtol=2e-5, atol=3e-5
            )
            candidates[name] = (field, cost)

        def rows():
            metadata = dict(sample=i, category=item["split"], name=item["idx"])
            for name, (field, cost) in candidates.items():
                if not np.isfinite(field).all():
                    raise ValueError((i, name))
                yield dict(
                    **metadata,
                    method=name,
                    ms=cost,
                    fallback=(fail or initial is None)
                    if name in [winner, "disparity"]
                    else False,
                    **metrics(field, item),
                )
            for name, third in [
                ("zero_hull", np.zeros_like(p)),
                ("disparity_hull", anchor),
            ]:
                # Minimize each of the two benchmark targets independently.
                def lower(target):
                    vectors = [
                        (f - third).transpose(2, 0, 1)[None].astype(np.float64)
                        for f in (d, p, target)
                    ]
                    return errors(*vectors)["triangle"][0]

                e = lower(item["gt_flow"])
                pm = lower(item["homo_field"])[: h // 2].mean()
                mask = item["mask"].astype(bool)
                yield dict(
                    **metadata,
                    method=name,
                    ms="",
                    fallback="",
                    epe=(e * mask).mean(),
                    pme=pm,
                    valid_epe=e[mask].mean(),
                    mask_fraction=mask.mean(),
                )

        write_rows(dest, rows())
        if (i + 1) % 25 == 0:
            print(i + 1, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    with torch.inference_mode():
        run(parser.parse_args())
