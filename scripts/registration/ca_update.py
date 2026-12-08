"""Fit corrections to HomoGAN's background motion from independent correspondences."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from ca_data import selected


def design(basis, points):
    # Bilinear for subpixel detector coordinates.
    xy=np.clip(points,0,[638.9999,358.9999])
    x,y=xy.astype(int).T
    dx,dy=(xy-np.column_stack([x,y])).T[:,:,None,None]
    return ((1-dy)*((1-dx)*basis[y,x]+dx*basis[y,x+1])
            +dy*((1-dx)*basis[y+1,x]+dx*basis[y+1,x+1]))


def update(basis, pts, dst, prior, *, scale, strength, depth=None):
    if len(pts)<12:
        return prior
    B=design(basis,pts)
    displacement=(dst-pts)
    w=prior.astype(np.float64)
    G=basis[12::24,12::24].reshape(-1,2,8).astype(np.float64)
    regularizer=strength*np.einsum('nki,nkj->ij',G,G)/len(G)
    for _ in range(8):
        residual=B@w-displacement
        r2=(residual**2).sum(axis=1)
        weight=(1+r2/scale**2)**-2 / len(pts)
        if depth is not None:
            weight*=depth
        hess=np.einsum("n,nki,nkj->ij",weight,B,B)+regularizer
        grad=np.einsum("n,nki,nk->i",weight,B,residual)+regularizer@(w-prior)
        delta=-np.linalg.lstsq(hess,grad,rcond=1e-8)[0]
        w+=delta
        if np.max(np.abs(delta))<.001:
            break
    return w


def point_error(basis,coefficients,points):
    p,q=points[:,0],points[:,1]
    x,y=p.astype(int).T
    pred=basis[y,x]@coefficients
    return np.linalg.norm(p+pred-q,axis=1).mean()


def run(args):
    root=Path("outputs/ca_homogan")
    basis=np.load(root/"basis.npy",mmap_mode="r")
    out=Path(args.output)
    tmp=out.with_suffix(".partial.csv")
    with tmp.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=["video","group","pair","method","error_px","fit_ms"])
        writer.writeheader()
        for group,video,paths in selected(args.split,args.per_video):
            for p in paths:
                labels=np.load(p,allow_pickle=True).item()
                pts=np.array(labels["matche_pts"][:6])
                with np.load(root/video/(p.stem+".npz")) as c:
                    prior=c['weight']
                with np.load(Path("outputs/ca_flow")/video/(p.stem+".npz")) as c:
                    g0,g1,t0,t1=[c[key] for key in ["g0","g1","t0","t1"]]
                with np.load(Path("outputs/matches/ca_lightglue")/video/(p.stem+".npz")) as c:
                    a,b=c["a"],c["b"]
                configs=[
                    ("base",None,None,0),
                    ("grid",g0,g1,.5),
                    ("texture",t0,t1,.5),
                    ("texture_tight",t0,t1,.25),
                    ("texture_wide",t0,t1,1.),
                    ("sparse",a,b,.75),
                ]
                for name,src,dst,scale in configs:
                    start=perf_counter()
                    coeff=prior if name=="base" else update(basis,src,dst,prior,scale=scale,strength=.05)
                    ms=(perf_counter()-start)*1000
                    writer.writerow(dict(video=video,group=group,pair=p.stem,method=name,
                                         error_px=point_error(basis,coeff,pts),fit_ms=round(ms,4)))
            f.flush()
    tmp.replace(out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=["dev","test"],required=True)
    p.add_argument("--per-video",type=int,default=0)
    p.add_argument("--output",required=True)
    run(p.parse_args())
