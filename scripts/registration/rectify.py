"""Re-match images in a common coordinate frame and estimate the residual warp.

A known displacement of the target sampling lattice probes pixel-phase effects.
All coordinates are removed from the probe frame before robust fitting.
"""
import argparse
import csv
import os
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

from common import read_image, scenes, warp, corner_error
from evaluate import robust


def extract_feature(model, img):
    t = torch.from_numpy(img).to("cuda", dtype=torch.float32)[None,None] / 255.
    return model.detectAndCompute(t)[0]


def refine(matcher, ref_feat, ref, target, base, shifts, tight):
    h, w = ref.shape
    valid0 = np.full_like(target, 255)
    pts0, pts1 = [], []
    for dx, dy in shifts:
        shift = np.array([[1.,0,dx],[0,1.,dy],[0,0,1.]])
        transform = base @ np.linalg.inv(shift)
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        view = cv2.warpPerspective(target, transform, (w,h), flags=flags)
        valid = cv2.warpPerspective(valid0, transform, (w,h), flags=flags)
        valid = cv2.erode(valid, np.ones((9,9),np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        feat = extract_feature(matcher, view)
        if len(feat['keypoints']) == 0:
            continue
        i,j = matcher.match(ref_feat["descriptors"],feat["descriptors"])
        a = ref_feat["keypoints"][i].cpu().numpy()
        b = feat["keypoints"][j].cpu().numpy()
        loc = np.rint(b).astype(int)
        loc = np.clip(loc, 0, [w-1, h-1])
        b = b - np.array([dx,dy])
        keep = (valid[loc[:,1],loc[:,0]] > 250) & (np.linalg.norm(a-b, axis=1) < 10)
        pts0.append(a[keep])
        pts1.append(b[keep])
    if not pts0:
        return base
    a, b = np.concatenate(pts0), np.concatenate(pts1)
    upd = robust(a,b,tight)
    return base if upd is None else base @ upd


def run(args):
    os.environ.setdefault("TORCH_HOME",str(Path("checkpoints").resolve()))
    sys.path.insert(0,str(Path("artifacts/upstream/xfeat").resolve()))
    from modules.xfeat import XFeat
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.manual_seed(0)
    matcher = XFeat(top_k=4096).eval()
    if matcher.dev.type != "cuda":
        raise RuntimeError("CUDA evaluation requested")
    out = Path(args.output)
    tmp = out.with_suffix(".partial.csv")
    with tmp.open("w") as f:
        cols = ["scene","frame","matcher","device","method","threshold","matches","corner_px","ms","front_ms"]
        writer = csv.DictWriter(f,fieldnames=cols)
        writer.writeheader()
        for scene in scenes(args.split):
            ref, S0 = read_image(scene,1)
            torch.cuda.synchronize()
            start=perf_counter()
            ref_feat=extract_feature(matcher,ref)
            torch.cuda.synchronize()
            extraction_ms=1000*(perf_counter()-start)
            for frame in range(2,7):
                target,S1 = read_image(scene,frame)
                truth=S1@np.loadtxt(scene/f"H_1_{frame}")@np.linalg.inv(S0)
                with np.load(Path("outputs/matches")/args.matcher/"cuda"/scene.name/f"{frame}.npz") as cache:
                    a,b,front=cache["pts0"],cache["pts1"],cache["front_ms"].item()
                start=perf_counter()
                base=robust(a,b,args.threshold)
                base_ms=(perf_counter()-start)*1000
                for method,shifts in [("base",[]),("rect0",[(0.,0.)]),
                                      ("rect4",[(0.25,0.25),(-0.25,0.25),(0.25,-0.25),(-0.25,-0.25)]),
                                      ("rect4wide",[(1.25,2.25),(-1.25,2.25),(1.25,-2.25),(-1.25,-2.25)])]:
                    start=perf_counter()
                    model=base
                    if shifts and base is not None:
                        model=refine(matcher,ref_feat,ref,target,base,shifts,1.0)
                    torch.cuda.synchronize()
                    ms=base_ms+(perf_counter()-start)*1000+(extraction_ms if shifts else 0)
                    writer.writerow(dict(scene=scene.name, frame=frame,matcher=args.matcher,device="cuda",
                                         method=method,threshold=args.threshold,matches=len(a),
                                         corner_px=corner_error(model,truth,ref.shape),
                                         ms=round(ms,4),front_ms=round(front,4)))
            f.flush()
    tmp.replace(out)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=["dev","test"],required=True)
    p.add_argument("--matcher",choices=["lightglue","xfeat"],required=True)
    p.add_argument("--threshold",type=float,required=True)
    p.add_argument("--output",required=True)
    with torch.inference_mode():
        run(p.parse_args())
