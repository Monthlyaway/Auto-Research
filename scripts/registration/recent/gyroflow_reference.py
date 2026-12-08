"""Run the released gyro-assisted optical-flow and camera-motion heads on GHOF."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from easydict import EasyDict

from ghof_final import sources, score
from confirmation import write_rows


def predictions(args):
    root = Path("artifacts/recent/GyroFlowPlus/source")
    sys.path.insert(0, str(root.resolve()))
    from model.net import UFlowSGFGyroHomo
    from transform.stn import get_grid, get_flow

    params = EasyDict(json.loads((root / "experiments/params.json").read_text()))
    net = UFlowSGFGyroHomo(params)
    ckpt = torch.load(
        "checkpoints/gyroflowplus/step_418600_homo.pth",
        map_location="cpu",
        weights_only=True,
    )
    net.load_state_dict(
        {k.removeprefix("module."): v for k, v in ckpt["state_dict"].items()},
        strict=True,
    )
    net.to(args.device).eval()
    clean, final, pairs = sources()
    grid = get_grid(1, 600, 800, 0)
    for split, items in [("clean", clean), ("final", final)]:
        for i, r in enumerate(items[: args.limit]):
            # Keep the stored channel order and the unpadded gyro input of upstream test.py.
            images = (
                torch.cat(
                    [torch.from_numpy(r[k]).permute(2, 0, 1) for k in ("img1", "img2")]
                )[None]
                .to(args.device)
                .float()
                / 255
            )
            h, w = images.shape[-2:]
            assert (h, w) == (600, 800)
            dh, dw = -h % 64, -w % 64
            top, left = dh // 2, dw // 2
            inputs = dict(
                imgs=F.pad(images, (left, dw - left, top, dh - top), mode="replicate"),
                gyro_field=get_flow(r["homo"][None], grid, h, w)[0].to(args.device),
            )
            if args.device == "cuda":
                torch.cuda.synchronize()
            start = perf_counter()
            output = net(inputs)
            fields = {
                m: output[k][0][0, :, top : top + h, left : left + w]
                .permute(1, 2, 0)
                .cpu()
                .numpy()
                for m, k in [
                    ("gyroflowplus", "flow_fw"),
                    ("gyroflowplus_homo", "homo_fw"),
                ]
            }
            duration = (perf_counter() - start) * 1000
            k = i if split == "clean" else pairs.get(i)
            ref = clean[k] if k is not None else None
            for method, field in fields.items():
                pme = ""
                if split == "clean":
                    pme = np.linalg.norm(
                        field[: h // 2] - r["homo_field"][: h // 2], axis=-1
                    ).mean()
                yield dict(
                    split=split,
                    sample=i,
                    category=r["split"],
                    name=r["idx"],
                    clean_id=k,
                    method=method,
                    device=args.device,
                    ms=duration,
                    pme=pme,
                    **score(field, r["gt_flow"], ref),
                )
            if (i + 1) % 50 == 0:
                print(split, i + 1, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    with torch.inference_mode():
        write_rows(args.output, predictions(args))
