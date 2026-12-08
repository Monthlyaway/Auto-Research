"""Apply the frozen release and the CA-developed correction to exact DAVIS motion."""

import argparse
from zipfile import ZipFile
from pathlib import Path

import cv2
import numpy as np
import torch
from camera import batch, load
from confirmation import basis_at, track_field, write_rows
from ca_external import H, W, video_frames, cases


def rows(args):
    model, params = load(args.model)
    basis = basis_at(H, W)
    count = 0
    with ZipFile(args.archive) as archive:
        for video, frame, img, mask in video_frames(archive):
            variants, xy, target = cases(video, frame, img, mask)
            x, y = xy.astype(int).T
            B = basis[y, x].astype(np.float64)
            for condition, im2 in variants:
                imgs = [img, im2]
                out = model(batch(imgs, params.crop_size, args.model))
                base = out["flow_f"][0].cpu().numpy()[y, x]
                tracks = track_field(imgs, out, basis)[0].numpy()[y, x]
                # Label-only diagnostic isolates how much the frozen residual family can express.
                coef = np.linalg.lstsq(
                    B.reshape(-1, 8), (target - base).reshape(-1), rcond=None
                )[0]
                for name, flow in [
                    ("released", base),
                    ("tracks", tracks),
                    ("basis_oracle", base + B @ coef),
                ]:
                    yield dict(
                        video=video,
                        frame=frame,
                        condition=condition,
                        model=args.model,
                        method=name,
                        points=len(xy),
                        error_px=np.linalg.norm(flow - target, axis=1).mean(),
                    )
            count += 1
            if args.limit and count >= args.limit:
                return
            if count % 10 == 0:
                print(count, video, flush=True)
    if count != 300:
        raise ValueError(count)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", default="data/davis/2017-480p.zip")
    p.add_argument("--model", choices=["camflow", "dmhomo"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    with torch.inference_mode():
        write_rows(Path(args.output), rows(args))
