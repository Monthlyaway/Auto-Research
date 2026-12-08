"""Evaluate saved gyro-supervised track weights against isolated GHOF-Cam labels."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import torch

from camera import load
from confirmation import basis_at, write_rows
from learn_tracks import TrackWeights, geometry, prepare_record, padded
from track_data import features


def evaluate(args):
    from dataset.data_loader import GhofBMK
    from evaluators import GHOFEvaluator

    ds = GhofBMK(args.params, "test")
    if len(ds) != 254:
        raise ValueError(len(ds))
    variants = {
        name: TrackWeights(name).cuda().eval()
        for name in ["uniform", "rank", "reverse_rank"]
    }
    for run in args.runs:
        path = Path(run)
        state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
        learner = TrackWeights(state["mode"])
        learner.load_state_dict(state["model"])
        if path.name in variants:
            raise ValueError(path)
        variants[path.name] = learner.cuda().eval()
    full_basis = None
    for idx in range(min(args.limit or len(ds), len(ds))):
        s = ds[idx]
        imgs = [ds.data[idx][k] for k in ("img1", "img2")]
        h, w = imgs[0].shape[:2]
        if full_basis is None or full_basis.shape[:2] != (h, w):
            full_basis = torch.from_numpy(basis_at(h, w)).cuda()
            _, reg = geometry(h, w)
            reg = reg.cuda()
        inputs = {
            k: s[k][None].cuda()
            for k in (
                "imgs_gray_full",
                "imgs_gray_patch",
                "imgs_rgb_full",
                "ganhomo_mask",
            )
        }
        targets = {k: s[k][None].cuda() for k in ("gt_flow", "homo_field", "mask")}
        torch.cuda.synchronize()
        start = perf_counter()
        out = args.net(inputs)
        torch.cuda.synchronize()
        net_ms = (perf_counter() - start) * 1000
        f = out["flow_f"]
        start = perf_counter()
        data = features(imgs, f[0].cpu().numpy(), out["mask_f"][0, 0].cpu().numpy())
        record = padded([prepare_record(dict(**data, height=h, width=w))], "cuda")
        torch.cuda.synchronize()
        track_ms = (perf_counter() - start) * 1000
        for label, m in [("released", None), *variants.items()]:
            start = perf_counter()
            field = f if m is None else f + (full_basis @ m(record, reg)[0])[None]
            torch.cuda.synchronize()
            duration = net_ms + (
                0 if m is None else track_ms + (perf_counter() - start) * 1000
            )
            epe, pme = GHOFEvaluator.compute_test_metrics(
                None, targets, dict(flow_f=field, flow_b=out["flow_b"])
            )
            yield dict(
                sample=idx,
                category=s["video_names"],
                method=label,
                epe=epe.item(),
                pme=pme.item(),
                ms=duration,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    with torch.inference_mode():
        args.net, args.params = load("camflow")
        write_rows(Path(args.output), evaluate(args))
