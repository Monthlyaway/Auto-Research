"""Verify a consumed batch against its frozen ranks and published training assets."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

from slim_plan import PLAN, STORE, save_json


def main(step):
    plan = np.load(PLAN / "train.npy", mmap_mode="r")
    cfg = json.loads((STORE / "refiner-affineloma-seed66/config.json").read_text())
    order = cfg["startup"]["first_batch_original_positions"]
    ranks = np.r_[order, np.delete(np.arange(plan.shape[1]), order)]
    assert sha256(plan.tobytes()).hexdigest() == cfg["plan"]
    assert sha256(plan[0, ranks].tobytes()).hexdigest() == cfg["startup"]["actual_epoch1_sha256"]
    progress=json.loads((STORE / "refiner-affineloma-seed66/progress.json").read_text())
    if not 1 <= step <= progress["optimizer_steps"]:
        raise ValueError(f"Optimizer step {step} has not been persisted")
    size=cfg["accumulation"]
    epoch,batch=divmod(step-1,(plan.shape[1]+size-1)//size)
    if epoch:
        ranks=np.arange(plan.shape[1])
    meta = json.loads((PLAN / "images.json").read_text())
    caches = list((STORE / "features").glob("*/config.json"))
    cache, = [p.parent for p in caches if json.loads(p.read_text())["gpu"] == cfg["gpu"]
              and json.loads(p.read_text())["weights"] == cfg["frontend_weights"]]
    pairs = []
    for rank in range(batch*size, min((batch+1)*size,plan.shape[1])):
        views = []
        for index in plan[epoch, ranks[rank]]:
            image, depth, K, _ = meta[index]
            path = (STORE / "gray1024" / image).with_suffix(".npz")
            dpath = STORE / "depth" / depth
            fpath = (cache / image).with_suffix(".npz")
            with np.load(path) as z, h5py.File(dpath, "r") as h5, np.load(fpath) as features:
                h, w = map(int, z["hw"])
                assert h5["depth"].shape == (h, w)
                np.testing.assert_allclose([2*K[0][2], 2*K[1][2]], [w, h], atol=1, rtol=0)
                gray = cv2.imdecode(z["png"], cv2.IMREAD_GRAYSCALE)
                assert gray.shape == (round(h*1024/max(h,w)), round(w*1024/max(h,w)))
                xy, desc = features["xy"], features["desc"]
                assert list(features["hw"]) == [1024, 1024] and xy.shape == (1, 2048, 2)
                assert desc.shape[:2] == xy.shape[:2] and np.isfinite(xy).all()
                if str(features["dtype"])=="torch.bfloat16":
                    assert desc.dtype==np.uint16 and not ((desc & 0x7f80)==0x7f80).any()
                else:
                    assert np.isfinite(desc).all()
                source = str(z["source"]) if "source" in z else f"D2-Net Undistorted_SfM/{image}"
                if "source_sha256" in z:
                    original_sha = str(z["source_sha256"])
                else:
                    d2 = STORE.parent / "patch2pix-megadepth/images" / image
                    original_sha = sha256(d2.read_bytes()).hexdigest() if d2.is_file() else None
                views.append(dict(image=image, depth=depth, original_hw=[h,w], original_source=source,
                                  original_sha256=original_sha, resized_pixels_sha256=sha256(gray.tobytes()).hexdigest(),
                                  original_depth_sha256=sha256(dpath.read_bytes()).hexdigest(),
                                  feature_cache_sha256=sha256(fpath.read_bytes()).hexdigest()))
        pairs.append(dict(cursor=rank, original_rank=int(ranks[rank]), views=views))
    save_json(Path(f"results/stage4_slim/batch-{step:06}.json"),
              dict(epoch=epoch+1, optimizer_step=step, plan_sha256=cfg["plan"], feature_directory=cache.name, pairs=pairs))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--step",type=int,default=2)
    main(parser.parse_args().step)
