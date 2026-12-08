"""Transfer dense flow and its preset 1-pixel projective fit to CA-Homo and DAVIS."""

import argparse
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import cv2
import numpy as np
import torch

from flow_baselines import predictor, project
from ca_data import selected, frames
from ca_external import cases, video_frames
from confirmation import write_rows
from camera import point_errors


def predictions(model, images):
    a, b = [
        torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        .permute(2, 0, 1)[None]
        .cuda()
        for im in images
    ]
    torch.cuda.synchronize()
    start = perf_counter()
    f = model(a, b)[0].permute(1, 2, 0).cpu().numpy()
    ms = (perf_counter() - start) * 1000
    t = perf_counter()
    h = project(f)
    return (f, h), (ms, ms + (perf_counter() - t) * 1000)


def ca_video(paths, video, model):
    anns = [np.load(p, allow_pickle=True).item() for p in paths]
    root = frames(video, {a[k] for a in anns for k in ("path1", "path2")})
    for p, ann in zip(paths, anns):
        imgs = [
            cv2.resize(cv2.imread(str(root / ann[k])), (640, 360))
            for k in ("path1", "path2")
        ]
        fs, ft = predictions(model, imgs)
        bs, bt = predictions(model, imgs[::-1])
        points = np.array(ann["matche_pts"][:6])
        for i, m in enumerate(["dense", "plane"]):
            forward, pme = point_errors(
                "generic",
                points,
                dict(
                    flow_f=torch.from_numpy(fs[i])[None],
                    flow_b=torch.from_numpy(bs[i])[None],
                ),
            )
            yield dict(
                pair=p.stem,
                method=m,
                error_px=forward,
                min_direction_px=pme,
                ms=ft[i] + bt[i],
            )


def run_ca(args, model):
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    count = 0
    for split in ["dev", "test"]:
        for g, v, paths in selected(split, 0):
            if args.limit:
                paths = paths[: args.limit]
            dest = root / (v + ".csv")
            if not dest.exists():
                write_rows(
                    dest,
                    (
                        dict(group=g, video=v, split=split, model=args.model, **r)
                        for r in ca_video(paths, v, model)
                    ),
                )
            count += len(paths)
            print(split, v, count, flush=True)
            if args.limit:
                return
    if count != 4200:
        raise ValueError(count)


def davis(args, model):
    count = 0
    with ZipFile("data/davis/2017-480p.zip") as z:
        for v, frame, img, mask in video_frames(z):
            variants, xy, target = cases(v, frame, img, mask)
            x, y = xy.astype(int).T
            for cond, im in variants:
                fields, times = predictions(model, [img, im])
                for m, f, t in zip(["dense", "plane"], fields, times):
                    yield dict(
                        video=v,
                        frame=frame,
                        condition=cond,
                        model=args.model,
                        method=m,
                        points=len(x),
                        error_px=np.linalg.norm(f[y, x] - target, axis=-1).mean(),
                        ms=t,
                    )
            count += 1
            if count % 20 == 0:
                print(count, v, flush=True)
            if args.limit and count >= args.limit:
                return
    if count != 300:
        raise ValueError(count)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["sea_native", "waft", "raft"], required=True)
    p.add_argument("--dataset", choices=["ca", "davis"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    with torch.inference_mode():
        model = predictor(args.model)
        if args.dataset == "ca":
            run_ca(args, model)
        else:
            write_rows(Path(args.output), davis(args, model))
