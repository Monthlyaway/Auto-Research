"""Select a frozen two-view motion model using out-of-fold spatial evidence."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from bonn_geometry import K as BONN_K
from openloris_office import digest, freeze
from rsvi_angular_modes import residual
from rsvi_density import weighted_fit
from rsvi_gap_matches import RoMaV2
from rsvi_initialization import physical_rows
from rsvi_two_frame import bearings, refine


def load_pair(dataset,scene,gap,i,folder,cfg):
    if dataset=="bonn":
        selected=cfg["selection"]["pairs"][i]
        with np.load(folder/f"{i:03d}.npz") as data:
            ac=data["acs"]
            assert (int(data["source"]),int(data["target"]))==(selected["source"],selected["target"])
            x,y=bearings(ac[:,:2]),bearings(ac[:,2:4])
            tau=data["tau"]
        fits=json.loads((folder/f"{i:03d}.json").read_text())
        start=next(r for r in fits if r["method"]=="7ac_example")
        k=BONN_K
        size=(640,480)
        key=[selected["source"],selected["target"]]
    elif dataset=="office":
        selected=cfg["selection"]["pairs"][i]
        key=selected["images"]
        gap=selected["gap"]
        k=np.asarray(cfg["selection"]["k"])
        size=cfg["selection"]["size"]
        with np.load(folder/f"{i:03d}.npz") as data:
            assert list(data["images"])==key
            pix=data["pixels"]
            idx=np.sort(np.random.default_rng(int(data["seed"])+557).choice(len(pix),500,replace=False))
            pix=pix[idx]
        x,y=[bearings((pix[:,j:j+2]-k[:2,2])/k.diagonal()[:2]) for j in (0,2)]
        tau=(pix[:,[1,3]].astype(float)+.5)/size[1]-.5
        f=json.loads((Path("outputs/openloris-solvers")/scene/f"{i:03d}.json").read_text())
        assert f["pair"]==selected
        start=next(r for r in f["rows"] if r["method"]=="far_5pt")
    else:
        selected=cfg["selection"]["pairs"][i]
        key=[selected["source_ns"],selected["target_ns"]]
        gap=selected["gap"]
        meta=cfg["matcher"]
        k=np.asarray(meta["k"])
        size=meta["size"]
        w,h=size
        scale=480/min(w,h)
        with np.load(folder/f"{i:03d}.npz") as data:
            assert list(data["stamps"])==key
            pts=torch.from_numpy(data["points"])
            idx=np.sort(np.random.default_rng(int(data["seed"])+557).choice(len(pts),500,replace=False))
            pts=pts[idx]
        uv=RoMaV2.to_pixel_coordinates(pts,h*scale,w*scale,h*scale,w*scale)
        x,y=[bearings((v.numpy()-.5-k[:2,2]*scale)/(k.diagonal()[:2]*scale)) for v in uv]
        tau=physical_rows(x,y,np.asarray(meta["k_dist"]),np.asarray(meta["distortion"]))
        fits=json.loads((Path("outputs/rsvi-far-gap-solvers")/scene/f"{i:03d}.json").read_text())
        start=next(r for r in fits if r["method"]=="native_5pt" and r["trial"]==0)
        assert [start["source_ns"],start["target_ns"]]==key
    p=x[:,:2]*k.diagonal()[:2]+k[:2,2]
    bins=np.clip(np.floor(4*p/np.array(size)).astype(int),0,3)
    cell=bins[:,0]+4*bins[:,1]
    return x,y,tau,k,cell,np.asarray(start["model"])[:4] if start["valid"] else None,key,gap


def contrast(x,y,tau,k,cell,which,start):
    tic=perf_counter()
    n=len(cell)
    hist=np.bincount(cell,minlength=16)
    use=hist>=4
    out=dict(eligible=int(use.sum()),counts=hist.tolist(),fold_sizes=[int(which.sum()),int(n-which.sum())])
    decision=False
    avg,se=None,None
    means=[]
    if start is not None and use.sum()>=4 and min(out["fold_sizes"])>=12:
        diff=np.empty(n)
        for flip in (False,True):
            train=which==flip
            test=~train
            central,_=refine(start,x[train],y[train],np.zeros_like(tau[train]),k)
            roll,w,_=weighted_fit(start,x[train],y[train],tau[train],k.diagonal()[:2],
                                  np.full(train.sum(),500/train.sum()))
            errors=[]
            for m,omega in ((central,np.zeros((2,3))),(roll,w)):
                e=residual(m[:3],m[3],omega,x[test],y[test],tau[test],k.diagonal()[:2]).ravel()
                errors.append(np.log1p(e**2))
            diff[test]=errors[0]-errors[1]
        assert np.isfinite(diff).all()
        means=(np.bincount(cell,weights=diff,minlength=16)[use]/hist[use]).tolist()
        avg=float(np.mean(means))
        se=float(np.std(means,ddof=1)/np.sqrt(len(means)))
        decision=avg>se
    return dict(**out,cell_gain=means,mean=avg,se=se,choose_physical=bool(decision),
                choose_zero_threshold=bool(avg is not None and avg>0),ms=1000*(perf_counter()-tic))


def solve(job):
    dataset,scene,gap,i,folder,cfg,dst=job
    x,y,tau,k,cell,start,key,gap=load_pair(dataset,scene,gap,i,folder,cfg)
    spatial=(cell%4+cell//4)%2==1
    random=np.random.default_rng(71849+i).permutation(spatial)
    results={label:contrast(x,y,tau,k,cell,fold,start) for label,fold in (("spatial",spatial),("random",random))}
    tmp=dst.with_suffix(".partial")
    tmp.write_text(json.dumps(dict(dataset=dataset,scene=scene,gap=gap,pair=i,key=key,folds=results),allow_nan=False)+"\n")
    tmp.replace(dst)


def run(a):
    source={"tum":"rsvi-native-gaps","bonn":"bonn-rs-romav2","office":"openloris-rs"}[a.dataset]
    for gap in ((10,20) if a.dataset=="bonn" else (None,)):
        path=Path("outputs")/source/a.scene
        if gap: path=path/f"stride{gap}"
        cfg=dict(selection=json.loads((path/"selection.json").read_text()),matcher=json.loads((path/"match-config.json").read_text()))
        if a.dataset=="bonn":
            assert (path/"solve.complete").exists()
        else:
            paired=Path("outputs")/("rsvi-far-gap-solvers" if a.dataset=="tum" else "openloris-solvers")/a.scene
            assert (paired/"complete").exists()
        output=a.output/a.dataset/a.scene
        if gap:output=output/f"stride{gap}"
        output.mkdir(parents=True,exist_ok=True)
        freeze(output/"config.json",dict(selection_sha=digest(path/"selection.json"),matcher_sha=digest(path/"match-config.json"),
                        implementation=digest(Path(__file__)),central_fit=digest(Path(refine.__code__.co_filename)),
                        angular_fit=digest(Path(weighted_fit.__code__.co_filename)),workers=a.workers))
        jobs=[]
        n=len(cfg["selection"]["pairs"])
        for i in range(1 if a.smoke else n):
            dst=output/f"{i:03d}.json"
            if not dst.exists(): jobs.append((a.dataset,a.scene,gap,i,path,cfg,dst))
        with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context("fork")) as pool:
            for j,_ in enumerate(pool.map(solve,jobs),1):
                if j%32==0 or a.smoke: print(a.dataset,a.scene,gap,j,flush=True)
        if a.smoke:return
        assert len(list(output.glob("???.json")))==n
        (output/"complete").write_text(str(n)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=["tum","bonn","office"],required=True)
    p.add_argument("--scene",required=True)
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-spatial-gate"))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    run(p.parse_args())
