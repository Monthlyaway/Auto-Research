"""Measure released SLiM and AffineLoMa on the same 540 short-side-480 HPatches pairs."""
import json
import math
from pathlib import Path
import platform
import sys
from time import perf_counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from common import corner_error, read_image, scenes
from openloris_office import digest, freeze
from summarize import auc

SLIM = Path("artifacts/recent/SLiM/source")
CHECKPOINT = SLIM/"ckpt/megadepth_19epochs.ckpt"
OUT = Path("outputs/stage4-slim-hpatches")
sys.path[:0]=[str(SLIM.resolve()), str(Path("artifacts/recent/LoMa/source/src").resolve())]
from configs.cfg_outdoor_test import get_cfg_defaults
from src.slim import SLiM
from loma import AffineLoMaB, LoMa


def elapsed(start):
    torch.cuda.synchronize()
    return 1000*(perf_counter()-start)


@torch.inference_mode()
def match_slim(model, images, stride):
    # Common canvas preserves pixel centers and aspect ratios and allows two-view feature concatenation.
    h,w=[32*math.ceil(max(im.shape[i] for im in images)/32) for i in (0,1)]
    data={}
    for i,image in enumerate(images):
        ih,iw=image.shape
        view=torch.from_numpy(image).cuda()[None,None].float()/255
        pad=(0,w-iw,0,h-ih)
        data[f"image{i}"]=F.pad(view,pad)
        data[f"mask{i}"]=F.pad(torch.ones_like(view,dtype=torch.bool),pad)[:,0,::stride,::stride]
    with torch.autocast("cuda",dtype=torch.float16):
        model(data)
    return [data[f"fine_coord_{i}"].detach().float().cpu().numpy() for i in (0,1)]


@torch.inference_mode()
def measure(model,method,folder,frame,seed,stride):
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    tic=perf_counter()
    both=[read_image(folder,i) for i in (1,frame)]
    images,transforms=zip(*both)
    read_ms=elapsed(tic)
    start=perf_counter()
    if method=="slim":
        p,q=match_slim(model,images,stride)
    else:
        # Same measured grayscale, source resize and target resize. LoMa tensor API handles each view separately.
        tensors=[torch.from_numpy(im).cuda()[None,None].float().expand(-1,3,-1,-1)/255 for im in images]
        p,q=model.match(*tensors)
    match_ms=elapsed(start)
    start=perf_counter()
    mask=np.isfinite(np.column_stack((p,q))).all(1)
    for pts,im in zip((p,q),images,strict=True):
        mask &= ((pts>=0)&(pts<im.shape[::-1])).all(1)
    valid=np.flatnonzero(mask)
    idx=np.sort(np.random.default_rng(seed).choice(valid,min(1000,len(valid)),replace=False))
    cv2.setRNGSeed(seed)
    H=None
    if len(idx)>=4:
        try:
            H,_=cv2.findHomography(p[idx],q[idx],cv2.RANSAC,3.,maxIters=10000,confidence=.999)
        except cv2.error:
            pass
    solve_ms=elapsed(start)
    total_ms=elapsed(tic)
    truth=transforms[1]@np.loadtxt(folder/f"H_1_{frame}")@np.linalg.inv(transforms[0])
    err=corner_error(H,truth,images[0].shape)
    return dict(method=method,scene=folder.name,frame=frame,seed=seed,matches=len(p),valid_points=len(valid),
                budget_used=len(idx),valid=bool(np.isfinite(err)),error=float(err) if np.isfinite(err) else None,
                read_ms=read_ms,match_ms=match_ms,solve_ms=solve_ms,end_to_end_ms=total_ms)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    cfg=get_cfg_defaults()
    model=SLiM(cfg.MODEL).cuda().eval()
    state=torch.load(CHECKPOINT,map_location="cpu",weights_only=False)
    model.load_state_dict(state["state_dict"],strict=True)
    models={"slim":model,"affineloma":LoMa(AffineLoMaB()).eval()}
    pairs=[(split,folder,frame) for split in ("dev","test") for folder in scenes(split) for frame in range(2,7)]
    assert len(pairs)==540 and len({(f.name,j) for _,f,j in pairs})==540
    report=dict(source=digest(Path(__file__)),checkpoint=digest(CHECKPOINT),gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__),opencv=cv2.__version__,cpu=platform.processor(),host=platform.node(),
                pairs=540,short_side=480,cap=1000,solver="OpenCV RANSAC 3px 10000 iterations confidence .999",
                order="alternate methods at each pair; one warm-up pair per method",slim="outdoor config; grayscale; fp16 autocast",
                affineloma="same grayscale input, native 2048 keypoints, tensor API",stride=cfg.DATASET.MGDPT_COARSE_SCALE)
    freeze(OUT/"config.json",report)
    for method,net in models.items():
        measure(net,method,pairs[0][1],pairs[0][2],49310,cfg.DATASET.MGDPT_COARSE_SCALE)
    rows=[]
    for i,(split,folder,frame) in enumerate(pairs):
        dst=OUT/f"{i:04d}.json"
        if not dst.exists():
            order=list(models) if i%2==0 else list(reversed(models))
            records=[dict(split=split,**measure(models[m],m,folder,frame,49311+i,cfg.DATASET.MGDPT_COARSE_SCALE)) for m in order]
            freeze(dst,records)
        rows.extend(json.loads(dst.read_text()))
        if (i+1)%100==0:
            print("pairs",i+1,flush=True)
    scores=[]
    for method in models:
        for split in ("all","test","dev"):
            subset=[r for r in rows if r["method"]==method and (split=="all" or r["split"]==split)]
            errors=[r["error"] if r["valid"] else np.inf for r in subset]
            scores.append(dict(method=method,split=split,pairs=len(subset),failed=int(np.isinf(errors).sum()),
                      auc=auc(errors,(3,5,10)).tolist(),
                      **{key:np.percentile([r[key] for r in subset],[50,90]).tolist()
                         for key in ("read_ms","match_ms","solve_ms","end_to_end_ms","budget_used")}))
    freeze(OUT/"scores.json",scores)
    print(json.dumps(scores),flush=True)


if __name__=="__main__":
    main()
