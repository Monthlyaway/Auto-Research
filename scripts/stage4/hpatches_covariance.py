"""Apply the frozen TUM ensemble and fixed-start homography refit to native HPatches."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from common import scenes, read_image, warp, corner_error
from covariance import refit
from covariance_transfer import frozen_models, predict
from evaluate import robust
from openloris_office import digest, freeze
from rsvi_hp_student import AFFINE, nested

OUT = Path("outputs/stage4-hpatches-covariance")


def evaluate(scene, frame, models):
    images = [cv2.imread(str(scene/f"{v}.ppm"), cv2.IMREAD_GRAYSCALE) for v in (1,frame)]
    (source,a), (_,b) = [read_image(scene,v) for v in (1,frame)]
    file = AFFINE/scene.name/f"{frame}.npz"
    with np.load(file) as parent:
        idx,p,q,jac = nested(parent,scene,frame,(a,b))
    tic = perf_counter()
    delta,cov = predict(models, images,p,q,jac)
    torch.cuda.synchronize()
    predict_ms = 1000*(perf_counter()-tic)
    left, right, revised = warp(p,a), warp(q,b), warp(q+delta,b)
    cov = b[:2,:2] @ cov @ b[:2,:2].T
    seed = int.from_bytes(sha256(f"hp-cov/{scene.name}/{frame}".encode()).digest()[:4],"big")
    shuffled = cov[np.random.default_rng(seed).permutation(len(p))]
    start = robust(left,right,3.)
    # Keep the raw-pose three-pixel mask fixed across methods; the legacy
    # refit computes its own mask for each observed target, so expose both effects.
    cases = dict(raw=(right,"uniform",cov),corrected=(revised,"uniform",cov),
                 weight=(right,"full",cov),both=(revised,"full",cov),shuffled=(revised,"full",shuffled))
    native_H = np.loadtxt(scene/f"H_1_{frame}")
    truth = b @ native_H @ np.linalg.inv(a)
    records = []
    for method,(dst,weight,matrix) in cases.items():
        tic = perf_counter()
        model = refit(left,dst,np.zeros_like(matrix),matrix,start,source.shape,weight) if start is not None else None
        ms = 1000*(perf_counter()-tic)
        error = corner_error(model,truth,source.shape)
        records.append(dict(method=method,valid=bool(np.isfinite(error)),corner_px=error if np.isfinite(error) else None,fit_ms=ms))
    base = corner_error(start,truth,source.shape)
    return dict(scene=scene.name,frame=frame,n=len(idx),cache=digest(file),predict_ms=predict_ms,
                start_corner_px=base if np.isfinite(base) else None,rows=records)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    models, hashes = frozen_models()
    OUT.mkdir(exist_ok=True)
    freeze(OUT/"config.json",dict(checkpoints=hashes,matcher=digest(AFFINE/"run.json"),threshold=3.,
           gpu=torch.cuda.get_device_name(),source=digest(Path(__file__)),transfer=digest(Path(predict.__code__.co_filename)),
           optimizer=digest(Path(refit.__code__.co_filename)),start="raw PoseLib, fixed across variants",
           inliers="distance to fixed start at variant target <= 3px",robust_loss="Cauchy 1.5, six updates"))
    for split in ("dev","test"):
        for scene in scenes(split):
            folder = OUT/split/scene.name
            folder.mkdir(exist_ok=True,parents=True)
            for frame in range(2,7):
                file = folder/f"{frame}.json"
                if not file.exists():
                    freeze(file,evaluate(scene,frame,models))
        count = len(list((OUT/split).glob("*/*.json")))
        assert count == (120 if split=="dev" else 420)
        (OUT/split/"complete").write_text(f"{count}\n")
        print(split,count,flush=True)
