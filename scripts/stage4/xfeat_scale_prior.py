"""Fit a scale-only displacement on actual training projections and test HPatches development."""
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
from train_xfeat_local import Dataset, schedule, SEED
from xfeat_hpatches_snapshot import SNAPSHOTS

OUT = Path("outputs/stage4-xfeat-scale-prior")


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    pairs, _, order, plan, _ = schedule()
    state = torch.load(SNAPSHOTS[0],map_location="cpu",weights_only=False)
    epoch, cursor, steps, draws, _ = state["progress"]
    assert epoch == 0 and steps == 500 and cursor == draws == 3000
    data = Dataset()
    fit_file = OUT/"fit.npz"
    freeze(OUT/"config.json", dict(source=digest(Path(__file__)), snapshot=digest(SNAPSHOTS[0]),
           plan=plan["plan_sha256"], draws=draws, steps=steps,
           target="same officially valid original projection and <=8px gate as local refiner",
           fit="componentwise medians per source and target scale, pooled across correspondences; global fallback",
           test="all 120 previously fixed HPatches development pairs",
           gpu=torch.cuda.get_device_name(), torch=str(torch.__version__)))
    if not fit_file.exists():
        offsets = [[] for _ in range(4)]
        for rank in range(cursor):
            pos = int(order[rank])
            m, known, delta = data.pair(pairs[0,pos], SEED+pos, True)
            if known is None:
                continue
            good = known & (delta.norm(dim=-1) <= 8)
            tag = 2*(m.scales[0]>1).long()+(m.scales[1]>1).long()
            d, g = delta[good].cpu().numpy(), tag[good].cpu().numpy()
            for k in range(4):
                offsets[k].append(d[g==k])
        offsets = [np.concatenate(rows) for rows in offsets]
        full = np.median(np.concatenate(offsets), axis=0)
        lookup = np.stack([np.median(x,axis=0) if len(x) else full for x in offsets])
        tmp = fit_file.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez(f, global_shift=full, by_scale=lookup, counts=[len(x) for x in offsets])
        tmp.replace(fit_file)
    with np.load(fit_file) as z:
        full, table = z["global_shift"], z["by_scale"]
        freeze(OUT/"offsets.json",dict(global_shift=full.tolist(), by_scale=table.tolist(), counts=z["counts"].tolist()))
    rows = []
    for i,(scene,num) in enumerate((s,i) for s in scenes("dev") for i in range(2,7)):
        images,trans = zip(*(read_image(scene,k) for k in (1,num)), strict=True)
        m = data.frontend.match(images,[im.shape[::-1] for im in images],26701+i,budget=1000)
        tag = (2*(m.scales[0]>1).long()+(m.scales[1]>1).long()).cpu().numpy()
        p,q = m.p.cpu().numpy(),m.q.cpu().numpy()
        H = robust(p,q,3.)
        gt = trans[1]@np.loadtxt(scene/f"H_1_{num}")@np.linalg.inv(trans[0])
        cov = np.broadcast_to(np.eye(2),(len(p),2,2))
        row = dict(scene=scene.name,frame=num)
        for name, delta in (("zero",0.),("global",full),("by_scale",table[tag])):
            h = refit(p,q+delta,np.zeros_like(cov),cov,H,images[0].shape,"uniform") if H is not None else None
            e = corner_error(h,gt,images[0].shape)
            row[name] = float(e) if np.isfinite(e) else None
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/"pairs.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    summary=[]
    for kind, group in [("all",frame),*frame.groupby(frame.scene.str[0])]:
        for name in ("zero","global","by_scale"):
            metrics = auc(group[name].fillna(np.inf),(3,5,10))
            summary.append(dict(kind=kind,arm=name,pairs=len(group),**dict(zip(("auc3","auc5","auc10"),metrics,strict=True))))
    result = pd.DataFrame(summary)
    result.to_csv(OUT/"summary.csv",index=False)
    print(result[result.kind=="all"].to_string(index=False))


if __name__ == "__main__":
    main()
