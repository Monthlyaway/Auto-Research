"""Test whether constant displacement or the released XFeat offset origin explains an HPatches gain."""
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
from summarize import auc
from xfeat_hpatches_snapshot import OUT as ORIGINAL, SNAPSHOTS
from xfeat_local import Frontend, LocalRefiner

OUT = Path("outputs/stage4-xfeat-hp-attribution")


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    front = Frontend()
    net = LocalRefiner().cuda().eval()
    net.load_state_dict(torch.load(SNAPSHOTS[0], map_location="cpu", weights_only=False)["model"])
    freeze(OUT/"config.json", dict(source=digest(Path(__file__)), snapshot=digest(SNAPSHOTS[0]),
           pairs="all HPatches 24 development sequences only", seed="26701 + pair index",
           chart="original fine loss labels source fractional coordinate 0..7; release subtracts 4 from index",
           methods="same raw initialization and uniform robust refit; source origin changes by +4 times source scale",
           gpu=torch.cuda.get_device_name(), torch=str(torch.__version__)))
    pairs = [(s,i) for s in scenes("dev") for i in range(2,7)]
    rows = []
    for i,(scene,num) in enumerate(pairs):
        images, transforms = zip(*(read_image(scene,j) for j in (1,num)), strict=True)
        m = front.match(images,[im.shape[::-1] for im in images],26701+i,budget=1000)
        p,q = m.p.cpu().numpy(),m.q.cpu().numpy()
        d = net(m)[0].cpu().numpy() if len(p) else q
        med = np.median(d,axis=0) if len(d) else np.zeros(2)
        origin = 4*m.scales[0].cpu().numpy()[:,None]
        unit = np.broadcast_to(np.eye(2),(len(p),2,2))
        H = robust(p,q,3.)
        truth = transforms[1] @ np.loadtxt(scene/f"H_1_{num}") @ np.linalg.inv(transforms[0])
        mean = np.broadcast_to(med, d.shape)
        shuffled = d[np.random.default_rng(5801+i).permutation(len(d))]
        variants = dict(uniform=(p,q), raw_student=(p,q+d), source_chart=(p+origin,q),
                        pair_median=(p,q+mean), shuffled=(p,q+shuffled), centered=(p,q+d-mean))
        rr = dict(scene=scene.name, frame=num, points=len(p), median_dx=float(med[0]), median_dy=float(med[1]))
        for arm,(a,b) in variants.items():
            h = refit(a,b,np.zeros_like(unit),unit,H,images[0].shape,"uniform") if H is not None else None
            e = corner_error(h,truth,images[0].shape)
            rr[arm] = e if np.isfinite(e) else None
        # The physically corrected source chart needs its own initialization; the
        # shared-start source shift alone can be rejected by the 3px inlier mask.
        corrected = p+origin
        Hc = robust(corrected,q,3.)
        out = refit(corrected,q,np.zeros_like(unit),unit,Hc,images[0].shape,"uniform") if Hc is not None else None
        e = corner_error(out,truth,images[0].shape)
        rr["source_chart_reinit"] = e if np.isfinite(e) else None
        expected = json.loads((ORIGINAL/f"{i:03d}.json").read_text())
        assert expected["scene"] == scene.name and expected["frame"] == num and expected["points"] == len(p)
        for ours, prior in (("uniform","uniform"),("raw_student","local_coords")):
            if rr[ours] is None:
                assert expected["errors"][prior] is None
            else:
                np.testing.assert_allclose(rr[ours], expected["errors"][prior], atol=2.e-5)
        rows.append(rr)
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"pairs.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    summary = []
    for kind,g in [("all",df),*df.groupby(df.scene.str[0])]:
        for arm in (*variants, "source_chart_reinit"):
            metrics = auc(g[arm].fillna(np.inf),(3,5,10))
            summary.append(dict(kind=kind,arm=arm,pairs=len(g),failed=g[arm].isna().sum(),
                                **dict(zip(("auc3","auc5","auc10"),metrics,strict=True))))
    table = pd.DataFrame(summary)
    table.to_csv(OUT/"summary.csv",index=False)
    print(table[table.kind=="all"].to_string(index=False))


if __name__ == "__main__":
    main()
