"""Diagnose Jacobian indexing in a symmetric dense matcher, at fixed sampled points."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from affine_fit import derivative,local_fit
from common import scenes,read_image,warp,corner_error
from confirmation import write_rows
from evaluate import robust
from rsvi_roma import SinglePair,extract_affine_correspondences_roma


def local_jac(field,xy,width,height):
    h,w=field.shape[:2]
    ij=np.rint((xy+1)*np.array([w,h])*.5-.5).astype(int)
    x,y=np.clip(ij,[1,1],[w-2,h-2]).T
    # A normalized grid step is 2 / dimension, and output scales back to sensor pixels.
    dx=(field[y,x+1]-field[y,x-1])*w/(4*width)
    dy=(field[y+1,x]-field[y-1,x])*h/(4*height)
    return np.stack([dx,dy],axis=-1)*np.array([width,height])[None,:,None]


class MatchedJacobians(SinglePair):
    def match(self,*args,**kwargs):
        warp,confidence=super().match(*args,**kwargs)
        self.warp=warp
        return warp,confidence

    def sample(self,warp,certainty,**kwargs):
        pts,conf=super().sample(warp,certainty,**kwargs)
        self.pts=pts.cpu().numpy()
        return pts,conf

    def corrected(self,width,height):
        field=self.warp.cpu().numpy()
        h,ww=field.shape[:2]
        if ww!=2*h: raise ValueError(("Expected symmetric square-grid warp",field.shape))
        w=ww//2
        left,right=field[:,:w],field[:,w:]
        p,q=self.pts[:,:2],self.pts[:,2:4]
        def lookup(tile,xy):
            ix=np.rint((xy+1)*np.array([w,h])*.5-.5).astype(int)
            x,y=np.clip(ix,[0,0],[w-1,h-1]).T
            return np.max(np.abs(tile[y,x]-self.pts),axis=1)
        df,db=lookup(left,p),lookup(right,q)
        if np.max(np.minimum(df,db))>1e-5:
            raise ValueError("A sampled match could not be traced to its branch")
        forward=df<=db
        jf=local_jac(left[:,:,2:4],p,width,height)
        jb=local_jac(right[:,:,:2],q,width,height)
        # A degenerate backward derivative is not locally invertible. Use the
        # available forward derivative at that same source, retaining all points.
        good=np.abs(np.linalg.det(jb))>1e-4
        branched=jf.copy()
        sel=~forward & good
        branched[sel]=np.linalg.inv(jb[sel])
        return jf,branched,forward,(~forward & ~good)


def resize_target(scene,frame,shape):
    im=cv2.imread(str(scene/f"{frame}.ppm"),cv2.IMREAD_GRAYSCALE)
    if im is None: raise FileNotFoundError(scene)
    h,w=shape
    sx,sy=w/im.shape[1],h/im.shape[0]
    target=cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA if min(sx,sy)<1 else cv2.INTER_LINEAR)
    mat=np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1.]])
    return target,mat


def rows(scene,model,smoke):
    src,S=read_image(scene,1)
    h,w=src.shape
    for frame in range(2,3 if smoke else 7):
        dst,T=resize_target(scene,frame,src.shape)
        truth=T@np.loadtxt(scene/f"H_1_{frame}")@np.linalg.inv(S)
        seed=int.from_bytes(sha256((scene.name+str(frame)).encode()).digest()[:4],"little")
        torch.manual_seed(seed)
        tic=perf_counter()
        acs=extract_affine_correspondences_roma(src,dst,np.eye(3),np.eye(3),height=h,width=w,roma_model=model,num_samples=500,device="cuda")
        ms=(perf_counter()-tic)*1000
        a,b=acs[:,:2]-.5,acs[:,2:4]-.5
        release=acs[:,[6,9,7,10]].reshape(-1,2,2)
        tic=perf_counter()
        jf,jb,forward,fallback=model.corrected(w,h)
        corr_ms=(perf_counter()-tic)*1000
        jac=derivative(truth,a)
        ok=np.linalg.norm(warp(a,truth)-b,axis=1)<3.
        base=robust(a,b,3.)
        for name,maps in [("released",release),("forward",jf),("branch",jb),("identity",np.broadcast_to(np.eye(2),jf.shape)),("oracle",jac)]:
            err=np.linalg.norm(jac-maps,axis=(1,2))
            fit=local_fit(base,a,b,maps,16) if base is not None else None
            corner=corner_error(fit,truth,src.shape)
            base_corner=corner_error(base,truth,src.shape)
            for zone,z in [("all",np.ones(len(ok),bool)),("inlier",ok),("inlier_forward",ok&forward),("inlier_backward",ok&~forward)]:
                yield dict(scene=scene.name,frame=frame,method=name,zone=zone,points=z.sum(),
                           mean_frob=err[z].mean() if z.any() else "",median_frob=np.median(err[z]) if z.any() else "",
                           q90_frob=np.quantile(err[z],.9) if z.any() else "",corner_px=corner,base_corner_px=base_corner,
                           match_ms=ms,correct_ms=corr_ms,inverse_fallbacks=fallback.sum(),seed=seed)


def run(a):
    from romatch import roma_outdoor
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    model=MatchedJacobians(roma_outdoor(device="cuda",use_custom_corr=False))
    out=a.output/a.split
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(split=a.split,smoke=a.smoke,repo_model="romatch==0.1.2",gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
             code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),source_shortside=480,samples=500,
             derivative_radius=16,affine_cutoff=1e-4,bases=["released","forward","branch","identity","oracle"])
    meta=out/"config.json"
    if meta.exists() and json.loads(meta.read_text())!=cfg: raise ValueError(meta)
    meta.write_text(json.dumps(cfg,indent=2)+"\n")
    for scene in scenes(a.split):
        target=out/(scene.name+".csv")
        if not target.is_file(): write_rows(target,rows(scene,model,a.smoke))
        print(scene.name,flush=True)
        if a.smoke: return


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-affines"))
    p.add_argument("--split",choices=["dev","heldout"],required=True)
    p.add_argument("--smoke",action="store_true")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with torch.inference_mode(): run(p.parse_args())
