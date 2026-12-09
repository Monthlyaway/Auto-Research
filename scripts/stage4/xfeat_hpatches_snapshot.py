"""Measure the MegaDepth-trained XFeat* heads on the fixed HPatches development scenes."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from common import scenes, read_image, corner_error
from covariance import refit
from evaluate import robust
from openloris_office import digest, freeze
from slim_plan import STORE
from summarize import auc
from train_uncertainty import predict_covariance
from xfeat_local import Frontend, LocalRefiner
from xfeat_search import SearchFrontend, SearchRefiner

OUT = Path("outputs/stage4-xfeat-hp-development")
SNAPSHOTS = (STORE/"validation-first-snapshots-edge04/xfeat.pt",
             STORE/"validation-xfeat-search-step1000-edge04/snapshot.pt")


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    pairs = [(s, i) for s in scenes("dev") for i in range(2,7)]
    assert len(pairs)==120
    frontends = [Frontend(), SearchFrontend()]
    heads = [LocalRefiner().cuda().eval(), SearchRefiner().cuda().eval()]
    configs = []
    for net, path in zip(heads, SNAPSHOTS, strict=True):
        state = torch.load(path, map_location="cpu", weights_only=False)
        net.load_state_dict(state["model"])
        configs.append(dict(snapshot=digest(path), steps=state["progress"][2]))
    freeze(OUT/"config.json", dict(inputs=configs, split="all 24 previously fixed development sequences",
           cap=1000, short_side=480, pose="PoseLib 3 px initialization, fixed six-iteration robust refit",
           gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), code=digest(Path(__file__))))
    rows = []
    for i, (scene, num) in enumerate(pairs):
        dest = OUT/f"{i:03d}.json"
        if not dest.exists():
            images, transforms = zip(*(read_image(scene,j) for j in (1,num)), strict=True)
            gt = transforms[1]@np.loadtxt(scene/f"H_1_{num}")@np.linalg.inv(transforms[0])
            matches = [f.match(images, [s.shape[::-1] for s in images], 26701+i, budget=1000) for f in frontends]
            np.testing.assert_array_equal(matches[0].p.cpu().numpy(), matches[1].p.cpu().numpy())
            np.testing.assert_array_equal(matches[0].q.cpu().numpy(), matches[1].q.cpu().numpy())
            p, q = matches[0].p.cpu().numpy(), matches[0].q.cpu().numpy()
            unit = np.broadcast_to(np.eye(2), (len(q),2,2))
            H = robust(p,q,3.)
            candidates = dict(uniform=(q,unit,"uniform"))
            for name, m, model in zip(("local","search"), matches, heads, strict=True):
                d, cov = predict_covariance(model(m)) if len(p) else (m.p, m.p.new_empty((0,2,2)))
                updated = q+d.cpu().numpy()
                candidates[name+"_coords"] = updated, unit, "uniform"
                candidates[name+"_weight"] = q, cov.cpu().numpy().astype(float), "full"
                candidates[name+"_both"] = updated, cov.cpu().numpy().astype(float), "full"
            def error(h):
                e = corner_error(h,gt,images[0].shape)
                return float(e) if np.isfinite(e) else None
            errors = dict(initial=error(H))
            for arm,(coords,cov,mode) in candidates.items():
                fit = refit(p,coords,np.zeros_like(cov),cov,H,images[0].shape,mode) if H is not None else None
                errors[arm] = error(fit)
            freeze(dest, dict(scene=scene.name, frame=num, points=len(p), errors=errors))
        rec = json.loads(dest.read_text())
        assert (rec["scene"], rec["frame"]) == (scene.name,num)
        rows.append(dict(scene=rec["scene"], frame=num, points=rec["points"], **rec["errors"]))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/"pairs.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    summary = []
    for kind, subset in [("all",frame), *frame.groupby(frame.scene.str[0])]:
        for arm in rec["errors"]:
            scores = auc(subset[arm].fillna(np.inf), (3,5,10))
            summary.append(dict(kind=kind, arm=arm, pairs=len(subset), failed=subset[arm].isna().sum(),
                           **dict(zip(("auc3","auc5","auc10"), scores, strict=True))))
    pd.DataFrame(summary).to_csv(OUT/"summary.csv", index=False)
    print(pd.DataFrame(summary).query("kind == 'all'").to_string(index=False))


if __name__ == "__main__":
    main()
