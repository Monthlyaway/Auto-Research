"""Cache deployment-only track evidence and separate gyro training targets."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.stats import rankdata
import torch

from camera import batch, load
from consistency import track_measurements


def train_examples(archive):
    with ZipFile(archive) as z:
        ids = sorted(
            int(m.group(1))
            for n in z.namelist()
            if (m := re.fullmatch(r"GHOF-Trainset/sample_(\d+)/img1.png", n))
        )
        for i in ids:
            root = f"GHOF-Trainset/sample_{i}/"
            imgs = [
                cv2.imdecode(
                    np.frombuffer(z.read(root + n), dtype=np.uint8), cv2.IMREAD_COLOR
                )
                for n in ("img1.png", "img2.png")
            ]
            H = np.load(BytesIO(z.read(root + "gyro_homo.npy"))).reshape(-1, 3, 3)
            yield i, imgs, H


def sensor_flow(H, xy, height):
    bands = np.minimum(xy[:, 1] // (height // len(H)), len(H) - 1).astype(int)
    xy1 = np.column_stack((xy, np.ones(len(xy))))
    p = (H[bands] @ xy1[..., None])[..., 0]
    return (p[:, :2] / (p[:, 2:] + 1e-6) - xy).astype(np.float32)


def features(images, field, mask):
    gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in images]
    h, w = gray[0].shape
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h))
    src, delta, cycle, photo = track_measurements(*gray, field)
    x, y = src.astype(int).T
    ranks = (rankdata(mask[y, x]) - 1) / max(1, len(x) - 1)
    texture = cv2.cornerMinEigenVal(gray[0], 3)
    motion = field[y, x]
    features = np.column_stack(
        (
            src[:, 0] / w,
            src[:, 1] / h,
            ranks,
            cycle / 0.35,
            photo / 22,
            np.log1p(texture[y, x] * 10000),
            gray[0][y, x] / 255,
            np.arcsinh(delta),
            np.arcsinh(motion / 5),
        )
    )
    return dict(
        src=src,
        delta=delta,
        features=features.astype(np.float32),
        ranks=ranks.astype(np.float32),
    )


def cache(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    model, params = load("camflow")
    count = 0
    for i, imgs, Hs in train_examples(args.archive):
        path = folder / f"{i:05}.npz"
        count += 1
        if not path.exists():
            h, w = imgs[0].shape[:2]
            assert imgs[1].shape == imgs[0].shape
            out = model(batch(imgs, params.crop_size, "camflow"))
            field = out["flow_f"][0].cpu().numpy()
            mask = out["mask_f"][0, 0].cpu().numpy()
            data = features(imgs, field, mask)
            gy, gx = np.mgrid[8 : h // 2 : 16, 8:w:16]
            xy = np.stack((gx, gy), -1).reshape(-1, 2)
            # Sensor data enters only this target. Fit input features derive from RGB.
            target = sensor_flow(Hs, xy, h) - field[gy, gx].reshape(-1, 2)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                **data,
                target=target,
                height=h,
                width=w,
                hashes=[sha256(im.tobytes()).hexdigest() for im in imgs],
            )
            tmp.replace(path)
        if count % 100 == 0:
            print(count, i, flush=True)
        if args.limit and count >= args.limit:
            return
    if count != 9568:
        raise ValueError(count)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", default="data/modern/ghof_train/GHOF-Trainset.zip")
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int)
    with torch.inference_mode():
        cache(p.parse_args())
