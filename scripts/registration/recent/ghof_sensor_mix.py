"""Test whether a motion sensor can replace part of a strong RGB homography estimate."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from flow_baselines import metrics, predictor, project
from confirmation import write_rows
from track_data import sensor_flow


def mixture_oracle(a, b, target, mask):
    d = b - a
    t = target - a
    length = np.einsum("...c,...c->...", d, d)
    dot = np.einsum("...c,...c->...", d, t)
    point = np.divide(dot, length, out=np.zeros_like(dot), where=length>0).clip(0,1)
    raw = np.linalg.norm(d * point[...,None] - t, axis=-1)
    # Convex sum of Euclidean residuals. Subgradients at zero include zero.
    ell, v, ss = length[mask].astype(float), dot[mask].astype(float), (t[mask].astype(float)**2).sum(1)
    lo, hi = 0., 1.
    for _ in range(32):
        w = (hi+lo)/2
        distance = np.sqrt(np.maximum(0,ss-2*w*v+w*w*ell))
        deriv = (w*ell-v) / np.maximum(distance, 1e-9)
        if deriv.sum()>0:
            hi=w
        else:
            lo=w
    w = (lo+hi)/2
    scalar=np.linalg.norm(d[mask]*w-t[mask],axis=1).mean()
    v0 = np.linalg.norm(t[mask],axis=1).mean()
    v1 = np.linalg.norm(d[mask]-t[mask],axis=1).mean()
    if scalar>min(v0,v1)+1e-5 or raw[mask].mean()>scalar+1e-5:
        raise ValueError(("Invalid oracle", w,scalar,v0,v1))
    return raw[mask].mean(),scalar,w


def weights(plane, gyro, observed):
    # Estimate one robust weight from the reserved grid cells.
    delta = gyro-plane
    res = observed-plane
    w=.5
    for _ in range(10):
        err=(w*delta-res)
        robust=1/(1+(err*err).sum(axis=-1)/(1.5**2))
        den=(robust*(delta*delta).sum(axis=-1)).sum()
        w=float(np.clip((robust*(delta*res).sum(axis=-1)).sum()/max(den,1e-9),0,1))
    return w


def scores(item, sea):
    start=perf_counter()
    imgs=[torch.from_numpy(cv2.cvtColor(item[k],cv2.COLOR_BGR2RGB)).permute(2,0,1)[None].cuda()
          for k in ("img1","img2")]
    dense=sea(*imgs)[0].permute(1,2,0).cpu().numpy()
    dense_ms=(perf_counter()-start)*1000
    h,w=dense.shape[:2]
    y,x=np.mgrid[:h,:w]
    gy,gx=np.mgrid[4:h:8,4:w:8]
    grid=np.stack((gx,gy),axis=-1)
    coords=np.stack((x,y),axis=-1)
    xy=coords.reshape(-1,2)
    H=item["homo"].reshape(-1,3,3)
    start=perf_counter()
    gyro=sensor_flow(H,xy,h).reshape(h,w,2)
    gyro_ms=(perf_counter()-start)*1000
    start=perf_counter()
    plane=project(dense)
    plane_ms=(perf_counter()-start)*1000
    start=perf_counter()
    # In the learned-weight-free residual criterion, estimate the homography
    # on the other grid cells. Score the weight on the reserved fourth.
    from evaluate import robust
    from common import warp
    checker=((gy//8)%2==0)&((gx//8)%2==0)
    pg=grid[~checker].astype(float)
    hom=robust(pg,pg+dense[gy[~checker],gx[~checker]],1.)
    if hom is None:
        raise ValueError("Degenerate cross-fit plane")
    p=grid[checker].astype(float)
    fit_w=weights(warp(p,hom)-p,gyro[gy[checker],gx[checker]],dense[gy[checker],gx[checker]])
    fit_ms=(perf_counter()-start)*1000
    start=perf_counter()
    direction=cv2.findHomography(grid.reshape(-1,2).astype(float),
                                 (grid+gyro[gy,gx]).reshape(-1,2),method=0)[0]
    gmean=(cv2.perspectiveTransform(xy[None].astype(float),direction)[0]-xy).reshape(h,w,2)
    band_residual=gyro-gmean
    band_ms=(perf_counter()-start)*1000
    both=gyro_ms+dense_ms+plane_ms
    for label,field,ms,weight in [
        ("rgb_plane",plane,dense_ms+plane_ms,0.),
        ("gyro",gyro,gyro_ms,1.),
        ("half",(gyro+plane)*.5,both,.5),
        ("observed_weight",plane+fit_w*(gyro-plane),both+fit_ms,fit_w),
        ("gyro_band_residual",plane+band_residual,both+band_ms,np.nan),
    ]:
        out=dict(method=label,weight=weight,pme_weight=weight,ms=ms,**metrics(field,item))
        yield out
    mask=item["mask"].astype(bool)
    target=item["gt_flow"]
    px,sc,coef=mixture_oracle(plane,gyro,target,mask)
    half=np.zeros_like(mask)
    half[:h//2]=True
    pp,sp,w_pose=mixture_oracle(plane,gyro,item["homo_field"],half)
    for label,ee,pm,weight,pm_w in [("point_oracle",px,pp,np.nan,np.nan),("pair_oracle",sc,sp,coef,w_pose)]:
        yield dict(method=label,weight=weight,pme_weight=pm_w,ms=np.nan,epe=ee*mask.mean(),pme=pm,
                   valid_epe=ee,mask_fraction=mask.mean())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("data/modern/camflow/GHOF-Cam.npy"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    a.output.mkdir(parents=True,exist_ok=True)
    meta=a.output/"config.json"
    cfg=dict(smoke=a.smoke,code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),torch=str(torch.__version__),
             gpu=torch.cuda.get_device_name(), complete_pairs=254, sea_weights="sea_native")
    if meta.exists() and json.loads(meta.read_text())!=cfg:
        raise ValueError(meta)
    meta.write_text(json.dumps(cfg,indent=2)+"\n")
    items=np.load(a.data,allow_pickle=True)
    if len(items)!=254:
        raise ValueError(len(items))
    with torch.inference_mode():
        net=predictor("sea_native")
        for i,r in enumerate(items[:2] if a.smoke else items):
            dst=a.output/f"{i:03d}.csv"
            if not dst.exists():
                write_rows(dst, (dict(sample=i,category=r["split"],name=r["idx"],**row) for row in scores(r,net)))
            if i%50==0:
                print(i,flush=True)
