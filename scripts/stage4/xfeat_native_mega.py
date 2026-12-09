"""Run the released XFeat* 10k outdoor setup and retain every pose outcome."""
import json
from pathlib import Path
import socket

import cv2
import numpy as np
import torch

from modules.eval.megadepth1500 import (MegaDepth1500, compute_pose_error, error_auc,
                                        estimate_pose_poselib, tensor2bgr)
from modules.xfeat import XFeat
from openloris_office import digest, freeze

OUT = Path("outputs/stage4-xfeat-native-mega")
INDEX = Path("artifacts/upstream/xfeat/assets/megadepth_1500.json")


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    parent = XFeat(top_k=10000)
    ds = MegaDepth1500(INDEX, "data/megadepth")
    assert len(ds) == 1500
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)
    freeze(OUT/"config.json", dict(index=digest(INDEX), release=digest(Path(estimate_pose_poselib.__code__.co_filename)),
           network=digest(Path(XFeat.refine_matches.__code__.co_filename)), weights=digest(Path("artifacts/upstream/xfeat/weights/xfeat.pt")),
           runner=digest(Path(__file__)), input="released image-specific resize dimensions, channel mean of BGR",
           pose="author PoseLib threshold 2.5 original px, 20 to 1000 RANSAC iterations; original per-view scales and K",
           setting="released XFeat* dual-scale top_k=10000, source fine matcher confidence >0.25, all accepted pairs",
           gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), host=socket.gethostname(),
           purpose="native accuracy; training concurrently on the GPU"))
    errors = []
    failures = 0
    for i, pair in enumerate(loader):
        dst = OUT/f"{i:04d}.json"
        names = ds.data[i]["pair_names"]
        if not dst.exists():
            p, q = parent.match_xfeat_star(tensor2bgr(pair["image0"]), tensor2bgr(pair["image1"]))
            p, q = p*pair["scale0"].numpy(), q*pair["scale1"].numpy()
            pair.update(pts0=p, pts1=q, ransac_thr=2.5)
            if len(p) >= 5:
                compute_pose_error(pair)
                angle = max(pair["R_err"], pair["t_err"])
            else:
                angle = np.inf
            freeze(dst, dict(i=i, names=names, points=len(p), error=float(angle) if np.isfinite(angle) else None))
        rec = json.loads(dst.read_text())
        assert rec["i"] == i and rec["names"] == names
        failures += rec["error"] is None
        errors.append(np.inf if rec["error"] is None else rec["error"])
        if (i+1)%250 == 0:
            print(i+1, flush=True)
    summary = {k:100*float(v) for k,v in error_auc(errors).items()}
    freeze(OUT/"scores.json", dict(pairs=len(errors), failures=failures, auc=summary))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
