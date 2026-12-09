"""Build exact synthetic homography labels on independent CA training video frames at actual XFeat proposals."""
import argparse
from hashlib import sha256
from pathlib import Path
import json
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch

from common import warp
from openloris_office import digest,freeze
from rsvi_patch_data import encode_patches

sys.path.insert(0,str(Path("artifacts/upstream/xfeat").resolve()))
from modules.xfeat import XFeat

DATA = Path("data/ca/distill_train_jpeg")
OUT = Path("outputs/stage4-warp-pairs")
CORPUS = Path("artifacts/upstream/ca_train_list.txt")
LONG_SIDE = 800


def local_frames(p,q):
    """Fit a local affine map to neighbouring observed displacements with two robust updates."""
    n=len(p)
    eye=np.broadcast_to(np.eye(2),(n,2,2)).copy()
    if n<8:
        return eye.astype(np.float32)
    distances,idx=cKDTree(p).query(p,k=min(17,n))
    # The estimated warp at an outlying proposal may still be usable. Fit
    # slopes around the weighted neighbour mean without forcing the central match.
    idx,distances=idx[:,1:],distances[:,1:]
    a,b=p[idx].astype(float),q[idx].astype(float)
    spatial=np.exp(-2*(distances/distances[:,-1:].clip(8))**2)
    w=spatial.copy()
    for _ in range(3):
        mass=w.sum(1)[:,None,None].clip(1e-9)
        u=a-(a*w[:,:,None]).sum(1)[:,None,:]/mass
        v=b-(b*w[:,:,None]).sum(1)[:,None,:]/mass
        u_t=(u*w[:,:,None]).transpose(0,2,1)
        # 3px ridge towards identity in poorly constrained directions.
        mat=np.linalg.solve(u_t@u+9*eye,u_t@v+9*eye)
        error=np.linalg.norm(u@mat-v,axis=2)
        w=spatial/(1+(error/3)**2)
    sv=np.linalg.svd(mat,compute_uv=False)
    use=(sv[:,-1]>.25)&(sv[:,0]<4)&(np.linalg.det(mat)>0)&(w.sum(1)>2)
    return np.where(use[:,None,None],mat.transpose(0,2,1),eye).astype(np.float32)


def match(net,images,seed):
    p,q=net.match_xfeat(*(v[...,None] for v in images),top_k=4096)
    ids=np.sort(np.random.default_rng(seed).choice(len(p),min(500,len(p)),replace=False))
    jac=local_frames(p,q)
    return p[ids].astype(np.float32),q[ids].astype(np.float32),jac[ids]


def render(image,rng):
    h,w=image.shape
    corners=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    norm=corners/[w-1,h-1]-.5
    phi=rng.uniform(-.45,.45)
    R=np.array([[np.cos(phi),-np.sin(phi)],[np.sin(phi),np.cos(phi)]])
    dst=((norm@R.T)*rng.uniform(.75,1.25,2)+rng.uniform(-.12,.12,(4,2))+.5)*[w-1,h-1]
    H=cv2.getPerspectiveTransform(corners,dst.astype(np.float32))
    im=cv2.warpPerspective(image,H,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    mask=cv2.warpPerspective(np.ones_like(image),H,(w,h),flags=cv2.INTER_NEAREST)
    im=(255*(im.astype(np.float32)/255)**rng.uniform(.65,1.6))*rng.uniform(.75,1.25)+rng.uniform(-18,18)
    im=cv2.GaussianBlur(im,(5,5),rng.uniform(.2,1.15))
    im+=rng.normal(0,rng.uniform(.4,4.5),im.shape).astype(np.float32)
    return im.clip(0,255).astype(np.uint8),cv2.erode(mask,np.ones((13,13),np.uint8)),H


def manifest():
    # Use the original train-video partition; all views derived from one video
    # belong to the same split, including frames already saved by CA extraction.
    names=sorted({s.split("/")[0] for s in CORPUS.read_text().split()},key=lambda s:sha256(("distill-v1/"+s).encode()).digest())
    assert len(names)==218
    rows=[]
    for i,name in enumerate(names):
        split="validation" if i<22 else "train"
        count=8 if split=="validation" else 12
        files=sorted((DATA/name).glob("*.jpg"),key=lambda f:sha256(("stage4/"+f.name).encode()).digest())
        assert len(files)>=count
        for file in files[:count]:
            seed=int.from_bytes(sha256(("stage4/"+name+"/"+file.name).encode()).digest()[:4],"big")
            rows.append(dict(split=split,video=name,path=str(file),seed=seed,sha=digest(file)))
    return rows


@torch.inference_mode()
def build():
    rows=manifest()
    net=XFeat(top_k=4096).eval()
    OUT.mkdir(parents=True,exist_ok=True)
    freeze(OUT/"manifest.json",rows)
    freeze(OUT/"config.json",dict(manifest=digest(OUT/"manifest.json"),train_list=digest(CORPUS),
           xfeat=digest(Path("artifacts/upstream/xfeat/weights/xfeat.pt")),pairs=len(rows),long_side=LONG_SIDE,
           budget=500,seed_policy="hash(video,frame)",source=digest(Path(__file__)),patch=digest(Path(encode_patches.__code__.co_filename)),
           gpu=torch.cuda.get_device_name(),torch=str(torch.__version__)))
    for i,r in enumerate(rows):
        dst=OUT/r["split"]/f"{i:04d}.npz"
        if dst.exists():
            continue
        dst.parent.mkdir(exist_ok=True)
        rng=np.random.default_rng(r["seed"])
        im=cv2.imread(r["path"],cv2.IMREAD_GRAYSCALE)
        s=LONG_SIDE/max(im.shape)
        im=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_LINEAR)
        a,ma,ha=render(im,rng)
        b,mb,hb=render(im,rng)
        H=hb@np.linalg.inv(ha)
        p,q,jac=match(net,(a,b),r["seed"])
        target=warp(p,H).astype(np.float32)
        # Remove padding-only detections from supervision, preserving the real
        # proposal list for validation and its ordinary downstream estimator.
        def inside(mask,xy):
            h,w=mask.shape
            u,v=np.rint(xy).T.astype(int)
            return (u>=0)&(v>=0)&(u<w)&(v<h)&(mask[v.clip(0,h-1),u.clip(0,w-1)]>0)
        supervise=inside(ma,p)&inside(mb,q)
        valid=inside(mb,target)&supervise
        good=valid&(np.linalg.norm(target-q,axis=1)<=6)
        assert np.isfinite(target).all()
        patches=encode_patches((a,b),(p,q),jac)
        with dst.with_suffix(".partial").open("wb") as f:
            np.savez(f,p=p,q=q,jac=jac,patch=patches,target=target,good=good,supervise=supervise,H=H,shape=im.shape,i=i)
        dst.with_suffix(".partial").replace(dst)
        if i%100==0:
            print(i,len(p),good.sum(),flush=True)
    assert all(len(list((OUT/s).glob("*.npz")))==n for s,n in (("train",2352),("validation",176)))
    (OUT/"complete").write_text(f"{len(rows)}\n")


if __name__=="__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    build()
