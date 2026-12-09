"""Evaluate the released 10k XFeat* and all twelve native ScanNet PoseLib thresholds."""
import json
from pathlib import Path
import socket

import cv2
import numpy as np
import torch

from modules.eval.scannet1500 import Scannet1500, compute_pose_error, estimate_pose
from modules.xfeat import XFeat
from openloris_office import digest, freeze
from rsvi_pose_report import auc

DATA = Path("data/scannet1500")
OUT = Path("outputs/stage4-xfeat-native-scannet")


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True, parents=True)
    parent = XFeat(top_k=10000)
    thresholds = Scannet1500.default_config["ransac_thresholds"]
    with np.load(DATA/"test.npz") as src:
        names, poses = src["name"], src["rel_pose"].reshape(-1, 3, 4)
    assert len(names) == len(poses) == 1500
    freeze(OUT/"config.json", dict(trainer="released XFeat* frozen checkpoint, native color, 10k two-scale proposals, all fine matches",
           pairs=digest(DATA/"test.npz"), ground_truth="relative transforms in the RoMa v2 public index",
           solver=digest(Path(estimate_pose.__code__.co_filename)), cutoffs=thresholds, primary=2.5,
           primary_rule="fixed before running, same original-pixel threshold as the outdoor native reference",
           gpu=torch.cuda.get_device_name(), host=socket.gethostname(), torch=str(torch.__version__),
           runner=digest(Path(__file__)), weights=digest(Path("artifacts/upstream/xfeat/weights/xfeat.pt"))))
    rows = []
    for i, (key, gt) in enumerate(zip(names, poses, strict=True)):
        dest = OUT/f"{i:04d}.json"
        if not dest.exists():
            sid, sub, a, b = map(int, key)
            folder = DATA/"scans_test"/f"scene{sid:04d}_{sub:02d}"
            ims = [cv2.imread(str(folder/"color"/f"{idx}.jpg"), cv2.IMREAD_COLOR) for idx in (a, b)]
            assert all(im is not None for im in ims)
            K = np.loadtxt(folder/"intrinsic/intrinsic_color.txt")
            p, q = parent.match_xfeat_star(*ims)
            errors = []
            for cutoff in thresholds:
                pose = estimate_pose(p, q, K, K, cutoff)
                val = max(compute_pose_error(gt, *pose[:2])) if pose is not None else np.inf
                errors.append(float(val) if np.isfinite(val) else None)
            freeze(dest, dict(i=i, key=key.tolist(), points=len(p), errors=errors))
        row = json.loads(dest.read_text())
        assert row["key"] == key.tolist() and len(row["errors"]) == len(thresholds)
        rows.append(row)
        if (i+1)%250 == 0:
            print("pairs", i+1, flush=True)
    scores = []
    for j, cutoff in enumerate(thresholds):
        errors = [r["errors"][j] for r in rows]
        values = [90. if v is None else v for v in errors]
        scores.append(dict(cutoff=cutoff, primary=cutoff==2.5, pairs=len(values), failures=sum(e is None for e in errors),
                           median_points=float(np.median([r["points"] for r in rows])),
                           **{f"auc{k}":float(100*auc(values, k)) for k in (5, 10, 20)}))
    freeze(OUT/"scores.json", scores)
    print([r for r in scores if r["primary"]][0], flush=True)


if __name__ == "__main__":
    main()
