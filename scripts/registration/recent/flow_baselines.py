"""Evaluate public generic flow and dominant-plane projection on GHOF-Cam."""

import argparse
import csv
from functools import partial
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import warp
from evaluate import robust


def predictor(name, device="cuda"):
    torch.hub.set_dir(str(Path("checkpoints/hub").resolve()))
    if name == "raft":
        from torchvision.models.optical_flow import raft_large, Raft_Large_Weights

        weights = Raft_Large_Weights.C_T_SKHT_V2
        model = raft_large(weights=weights).to(device).eval()
        transform = weights.transforms()
        return lambda a, b: model(*transform(a, b), num_flow_updates=12)[-1]

    if name.startswith("sea"):
        root = Path("artifacts/recent/SEA-RAFT/source")
        sys.path.insert(0, str((root / "core").resolve()))
        from raft import RAFT
        from safetensors import safe_open
        from safetensors.torch import load_file
        from torchvision.models import resnet34

        config = SimpleNamespace(
            **json.loads((root / "config/eval/spring-M.json").read_text())
        )
        # Strict full checkpoint load below supplies every ResNet parameter.
        with patch(
            "torchvision.models.resnet34",
            side_effect=lambda **kw: resnet34(weights=None),
        ):
            model = RAFT(config)
        path = "checkpoints/sea-raft/spring-M.safetensors"
        state = load_file(path)
        with safe_open(path, framework="pt") as tensors:
            for alias, source in tensors.metadata().items():
                state[alias] = state[source]
        model.load_state_dict(state, strict=True)
        model.to(device).eval()

        def flow(a, b):
            size = a.shape[-2:]
            a, b = a.float(), b.float()
            if name == "sea_half":
                a, b = [
                    F.interpolate(
                        x, scale_factor=0.5, mode="bilinear", align_corners=False
                    )
                    for x in (a, b)
                ]
            out = model(a, b, iters=config.iters, test_mode=True)
            pred = out["flow"][-1]
            if name == "sea_uncertainty":
                # The released demo shows mixture-weighted log Laplace scale.
                info = out["info"][-1]
                weights = info[:, :2].softmax(dim=1)
                scales = torch.stack(
                    (
                        info[:, 2].clamp(0, config.var_max),
                        info[:, 3].clamp(config.var_min, 0),
                    ),
                    dim=1,
                )
                return pred, (weights * scales).sum(1)
            if name == "sea_half":
                pred = 2 * F.interpolate(
                    pred, size=size, mode="bilinear", align_corners=False
                )
            return pred

        return flow

    root = Path("artifacts/recent/WAFT/source")
    sys.path.insert(0, str(root.resolve()))
    import timm
    from inference_tools import InferenceWrapper
    from model import waft_a1

    cfg = SimpleNamespace(**json.loads((root / "config/a1/tar-c-t.json").read_text()))
    create = timm.create_model

    def offline_model(*args, **kwargs):
        kwargs["pretrained"] = False
        return create(*args, **kwargs)

    # All branch weights must be present in the released downstream checkpoint.
    with (
        patch.object(timm, "create_model", side_effect=offline_model),
        patch.object(
            waft_a1,
            "DepthAnythingFeature",
            partial(waft_a1.DepthAnythingFeature, pretrained=False),
        ),
    ):
        model = waft_a1.ViTWarpV8(cfg)
    state = torch.load(
        "checkpoints/waft/tar-c-t.pth", map_location="cpu", weights_only=True
    )
    model.load_state_dict(state, strict=True)
    wrapper = InferenceWrapper(
        model.to(device).eval(), scale=0, train_size=cfg.image_size
    )
    return lambda a, b: wrapper.calc_flow(a.float(), b.float())["flow"][-1]


def project(field):
    # Fit using only observed image flow on a fixed grid. The valid GT mask is reserved for scoring.

    h, w = field.shape[:2]
    y, x = np.mgrid[4:h:8, 4:w:8]
    a = np.stack((x, y), -1).reshape(-1, 2)
    H = robust(a, a + field[y, x].reshape(-1, 2), 1.0)
    if H is None:
        return np.zeros_like(field)
    y, x = np.mgrid[:h, :w]
    pts = np.stack((x, y), -1).reshape(-1, 2)
    return (warp(pts, H) - pts).reshape(h, w, 2).astype(np.float32)


def metrics(f, item):
    mask = item["mask"]
    gt = item["gt_flow"]
    err = np.linalg.norm(f - gt, axis=-1)
    half = len(f) // 2
    return dict(
        epe=np.mean(err * mask),
        pme=np.linalg.norm(f[:half] - item["homo_field"][:half], axis=-1).mean(),
        valid_epe=err[mask.astype(bool)].mean(),
        mask_fraction=mask.astype(bool).mean(),
    )


def run(args):
    net = predictor(args.model)
    data = np.load("data/modern/camflow/GHOF-Cam.npy", allow_pickle=True)
    assert len(data) == 254
    out = Path(args.output)
    tmp = out.with_suffix(".partial.csv")
    with tmp.open("w") as f:
        writer = None
        for i, item in enumerate(data[: args.limit]):
            # The release stores OpenCV BGR, checked against its identity-baseline PNG.
            imgs = [
                torch.from_numpy(cv2.cvtColor(item[k], cv2.COLOR_BGR2RGB))
                .permute(2, 0, 1)[None]
                .cuda()
                for k in ("img1", "img2")
            ]
            torch.cuda.synchronize()
            start = perf_counter()
            field = net(*imgs)[0].permute(1, 2, 0).cpu().numpy()
            ms = (perf_counter() - start) * 1000
            if field.shape != item["gt_flow"].shape or not np.isfinite(field).all():
                raise ValueError((i, field.shape))
            start = perf_counter()
            plane = project(field)
            fit_ms = (perf_counter() - start) * 1000
            for label, pred, cost in [
                (args.model, field, ms),
                (args.model + "_plane", plane, ms + fit_ms),
            ]:
                row = dict(
                    sample=i,
                    category=item["split"],
                    method=label,
                    **metrics(pred, item),
                    ms=cost,
                )
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
            if (i + 1) % 20 == 0:
                f.flush()
                print(i + 1, args.model, flush=True)
    tmp.replace(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model", choices=["raft", "sea_half", "sea_native", "waft"], required=True
    )
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int)
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    with torch.inference_mode():
        run(p.parse_args())
