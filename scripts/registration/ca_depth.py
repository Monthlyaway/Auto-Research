"""Evaluate relative-depth evidence for planar background alignment."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from ca_data import ROOT, score, selected
from common import warp
from evaluate import robust

WEIGHTS = Path("checkpoints/depth-anything-v2-small")
COORD = np.array([[1/320,0,-1],[0,1/320,-180/320],[0,0,1.]])
INV = np.linalg.inv(COORD)


def depth_cache(names, folder, dest):
    processor = AutoImageProcessor.from_pretrained(WEIGHTS, use_fast=False)
    model = AutoModelForDepthEstimation.from_pretrained(WEIGHTS).eval().cuda()
    for n in names:
        path = dest / (n + ".npz")
        if path.exists():
            continue
        im = cv2.resize(cv2.imread(str(folder/n)),(640,360))
        rgb = cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
        torch.cuda.synchronize()
        start=perf_counter()
        x = processor(images=rgb,return_tensors="pt").pixel_values.cuda()
        with torch.inference_mode():
            output = model(pixel_values=x).predicted_depth[:,None]
            disp = torch.nn.functional.interpolate(output,size=im.shape[:2],mode="bicubic",
                                                    align_corners=False)[0,0].float().cpu().numpy()
        ms=(perf_counter()-start)*1000
        temp=path.with_suffix(".tmp.npz")
        np.savez_compressed(temp,disp=disp.astype(np.float16),ms=ms)
        temp.replace(path)


def depth_camera(a,b,d,H):
    """Fit x' ~ M[x,y,1] + v*d using robust reprojection IRLS.

    An affine disparity map for a physical plane produces a homography.
    Inputs d are centered and scaled by match-depth quantiles upstream.
    """
    if len(a)<12:
        return None
    x = warp(a,COORD)
    y = warp(b,COORD)
    X = np.column_stack([x,np.ones(len(x)),d])
    init=COORD@H@INV
    P=np.column_stack([init/init[2,2],np.zeros(3)])
    # Fix P[2,2]=1 and solve the remaining 11 entries.
    for _ in range(10):
        U=X@P.T
        z=U[:,2:]
        safe=np.abs(z[:,0])>1e-3
        z=np.where(safe[:,None],z,1.)
        uv=U[:,:2]/z
        r=(uv-y)
        pixel_err=np.linalg.norm(r,axis=1)*320
        w=np.sqrt(safe*1/(1+(pixel_err/1.5)**2))
        j=np.zeros((len(a),2,11))
        xz=X/z
        j[:,0,:4]=xz
        j[:,1,4:8]=xz
        j[:,:,8:]=-uv[:,:,None]*xz[:,None,[0,1,3]]
        A=(j*w[:,None,None]).reshape(-1,11)
        delta=-np.linalg.lstsq(A,(r*w[:,None]).ravel(),rcond=1e-7)[0]
        P[:2]+=delta[:8].reshape(2,4)
        P[2,[0,1,3]]+=delta[8:]
        if np.max(np.abs(delta)) < 1e-6:
            break
    return P


def plane_h(P,n):
    norm_H = P[:,:3] + np.outer(P[:,3],n)
    return INV@norm_H@COORD


def run(args):
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    output=Path(args.output)
    temp=output.with_suffix(".partial.csv")
    with temp.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=["video","group","pair","method","error_px","fallback","depth_ms"])
        writer.writeheader()
        for group,video,paths in selected(args.split,args.per_video):
            data=[(p,np.load(p,allow_pickle=True).item()) for p in paths]
            names=sorted({label["path1"] for _,label in data})
            dest=Path("outputs/ca_depth")/video
            dest.mkdir(parents=True,exist_ok=True)
            depth_cache(names, ROOT/"frames"/video, dest)
            for p,label in data:
                with np.load(Path("outputs/matches/ca_lightglue")/video/(p.stem+".npz")) as cache:
                    a,b=cache["a"],cache["b"]
                with np.load(dest/(label["path1"]+".npz")) as cache:
                    disp,ms=cache["disp"].astype(np.float32),cache["ms"].item()
                xy=np.rint(a).astype(int)
                d=disp[xy[:,1],xy[:,0]]
                H=robust(a,b,1.5)
                base=H if H is not None else np.eye(3)
                results={"base":H}
                if len(d)>=12:
                    lo,hi=np.quantile(d,[.1,.9])
                    z=(d-lo)/max(hi-lo,1e-4)
                    for frac in [.35,.6,.8]:
                        keep=z<=np.quantile(z,frac)
                        results[f"far{frac}"]=robust(a[keep],b[keep],1.5)
                    P=depth_camera(a,b,z,base)
                    if P is not None:
                        for q in [.1,.25,.5,.75]:
                            results[f"camera{q}"]=plane_h(P,np.array([0,0,np.quantile(z,q)]))
                for name in ["base","far0.35","far0.6","far0.8","camera0.1","camera0.25","camera0.5","camera0.75"]:
                    model=results.get(name)
                    fallback=model is None or not np.isfinite(model).all()
                    H_est=base if fallback else model
                    writer.writerow(dict(video=video,group=group,pair=p.stem,method=name,fallback=int(fallback),
                                         error_px=score(H_est,label["matche_pts"]),depth_ms=round(ms,3)))
            print(video,len(paths),flush=True)
            f.flush()
    temp.replace(output)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=["dev","test"],required=True)
    p.add_argument("--per-video",type=int,default=0)
    p.add_argument("--output",required=True)
    run(p.parse_args())
