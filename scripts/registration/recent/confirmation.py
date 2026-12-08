"""Confirm the frozen image-guided correction on CA-Homo and GHOF-Cam."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from camera import batch, load, point_errors
from consistency import correction, tangent
from ca_data import selected, frames


def basis_at(h, w):
    y, x = np.mgrid[:h, :w].astype(np.float32)
    return tangent(np.stack((x, y), axis=-1), (h, w))


def track_field(images, output, basis, reverse=False):
    i = int(reverse)
    suffix = "b" if reverse else "f"
    gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in images]
    field = output["flow_" + suffix][0].cpu().numpy()
    confidence = output["mask_" + suffix][0, 0].cpu().numpy()
    if confidence.shape != gray[i].shape:
        confidence = cv2.resize(confidence, gray[i].shape[::-1])
    return torch.from_numpy(correction(gray[i], gray[1 - i], field, confidence, basis))[
        None
    ]


def ca_rows(model, params, name, video, group, paths, split, basis):
    anns = [np.load(p, allow_pickle=True).item() for p in paths]
    folder = frames(video, {a[k] for a in anns for k in ("path1", "path2")})
    for idx, (path, ann) in enumerate(zip(paths, anns)):
        images = [
            cv2.resize(cv2.imread(str(folder / ann[k])), (640, 360))
            for k in ("path1", "path2")
        ]
        points = np.asarray(ann["matche_pts"][:6])
        torch.cuda.synchronize()
        t = perf_counter()
        out = model(batch(images, params.crop_size, name))
        torch.cuda.synchronize()
        ms = (perf_counter() - t) * 1000
        t = perf_counter()
        forward = track_field(images, out, basis)
        forward_ms = (perf_counter() - t) * 1000
        t = perf_counter()
        backward = track_field(images, out, basis, reverse=True)
        backward_ms = (perf_counter() - t) * 1000
        for label, pred, extra in [
            ("released", out, 0.0),
            ("tracks", dict(flow_f=forward, flow_b=backward), forward_ms + backward_ms),
        ]:
            err, pme = point_errors(name, points, pred)
            yield dict(
                group=group,
                video=video,
                pair=path.stem,
                split=split,
                development_300=split == "dev" and idx < 30,
                model=name,
                method=label,
                error_px=err,
                min_direction_px=pme,
                ms=ms + extra,
                forward_extra_ms=forward_ms if label == "tracks" else 0.0,
            )


def write_rows(path, rows):
    tmp = path.with_suffix(".partial.csv")
    with tmp.open("w") as stream:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
    tmp.replace(path)


def ca(args, model, params):
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    basis = basis_at(360, 640)
    total = 0
    for split in ("dev", "test"):
        for group, video, paths in selected(split, 0):
            if args.limit:
                paths = paths[: args.limit]
            shard = root / f"{video}.csv"
            if shard.exists():
                with shard.open() as s:
                    prev = list(csv.DictReader(s))
                expected = {(p.stem, m) for p in paths for m in ("released", "tracks")}
                if (
                    len(prev) != len(expected)
                    or {(r["pair"], r["method"]) for r in prev} != expected
                    or any(
                        r["model"] != args.model or r["split"] != split for r in prev
                    )
                ):
                    raise ValueError(shard)
            else:
                write_rows(
                    shard,
                    ca_rows(
                        model, params, args.model, video, group, paths, split, basis
                    ),
                )
            total += len(paths)
            print(video, total, flush=True)
            if args.limit:
                return
    if total != 4200:
        raise ValueError(total)


def ghof_rows(args, model, params):
    from dataset.data_loader import GhofBMK
    from evaluators import GHOFEvaluator

    ds = GhofBMK(params, phase="test")
    if len(ds) != 254:
        raise ValueError(len(ds))
    basis = None
    for idx in range(min(args.limit or len(ds), len(ds))):
        sample = ds[idx]
        imgs = [ds.data[idx][k] for k in ("img1", "img2")]
        h, w = imgs[0].shape[:2]
        if basis is None or basis.shape[:2] != (h, w):
            basis = basis_at(h, w)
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
        t = perf_counter()
        out = model(inputs)
        torch.cuda.synchronize()
        base_ms = (perf_counter() - t) * 1000
        t = perf_counter()
        f = track_field(imgs, out, basis).cuda()
        torch.cuda.synchronize()
        extra = (perf_counter() - t) * 1000
        for label, field, cost in [
            ("released", out["flow_f"], 0.0),
            ("tracks", f, extra),
        ]:
            epe, pme = GHOFEvaluator.compute_test_metrics(
                None, targets, dict(flow_f=field, flow_b=out["flow_b"])
            )
            mask = targets["mask"][0, 0].bool()
            gt = targets["gt_flow"][0].permute(1, 2, 0)
            valid = (field[0] - gt).norm(dim=-1)[mask]
            yield dict(
                sample=idx,
                category=sample["video_names"],
                method=label,
                epe=epe.item(),
                pme=pme.item(),
                valid_epe=valid.mean().item() if valid.numel() else "",
                mask_fraction=mask.float().mean().item(),
                ms=base_ms + cost,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["ca", "ghof"])
    p.add_argument("--model", required=True, choices=["camflow", "dmhomo"])
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--checkpoint", type=Path, help="Fine-tuned CamFlow best.pt")
    args = p.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    with torch.inference_mode():
        model, params = load(args.model)
        if args.checkpoint:
            if args.model != "camflow":
                p.error("Adaptation checkpoint requires CamFlow")
            model.load_state_dict(
                torch.load(args.checkpoint, map_location="cpu", weights_only=True)[
                    "net"
                ],
                strict=True,
            )
        if args.dataset == "ca":
            ca(args, model, params)
        elif args.model == "camflow":
            write_rows(Path(args.output), ghof_rows(args, model, params))
        else:
            p.error("GHOF requires CamFlow")
