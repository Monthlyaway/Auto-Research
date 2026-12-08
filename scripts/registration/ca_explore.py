"""Identify recoverable background-alignment errors on disjoint real videos."""
import argparse
import csv
import os
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from ca_data import ROOT, selected, frames, read, score
from common import warp
from evaluate import robust
from ncc import direct_ncc


def hypotheses(a, b):
    # A separately fit pool exposes motion ambiguity without using test labels.
    d = np.minimum(a, np.array([639,359])-a) / [640,360]
    border = d.min(axis=1) < 0.20
    result = {"base075":robust(a,b,0.75), "base15":robust(a,b,1.5), "base30":robust(a,b,3.)}
    result["border"] = robust(a[border], b[border], 1.5)
    for col, coord in enumerate(("x","y")):
        split = (320,180)[col]
        for group, mask in [("lo",a[:,col]<split), ("hi",a[:,col]>=split)]:
            result[coord+group] = robust(a[mask],b[mask],1.5)
    if result["base15"] is not None:
        mask = np.linalg.norm(warp(a,result["base15"]) - b,axis=1) > 1.5
        result["residual"] = robust(a[mask],b[mask],1.)
    return result


def run(args):
    sys.path.insert(0,str(Path("artifacts/upstream/lightglue").resolve()))
    os.environ.setdefault("TORCH_HOME",str(Path("checkpoints").resolve()))
    from lightglue import LightGlue, SuperPoint
    torch.manual_seed(0)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    ext = SuperPoint(max_num_keypoints=1024).eval().cuda()
    net = LightGlue(features="superpoint").eval().cuda()
    out = Path(args.output)
    tmp = out.with_suffix(".partial.csv")
    with tmp.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=["video","group","pair","matches","method","error_px","fallback","ms_candidates"])
        writer.writeheader()
        for group,video,paths in selected(args.split,args.per_video):
            data = [(p,np.load(p,allow_pickle=True).item()) for p in paths]
            names={a[k] for _,a in data for k in ["path1","path2"]}
            folder=frames(video,names)
            def extract(name):
                t=torch.from_numpy(read(folder/name)).cuda().float()[None,None]/255
                return ext.extract(t,resize=None)
            cache_root=Path("outputs/matches/ca_lightglue")/video
            cache_root.mkdir(parents=True,exist_ok=True)
            feats={}
            for path,label in data:
                n0,n1=label["path1"],label["path2"]
                cached = cache_root / (path.stem + ".npz")
                if not cached.exists():
                    for n in (n0,n1):
                        if n not in feats:
                            feats[n]=extract(n)
                    indices=net({"image0":feats[n0],"image1":feats[n1]})["matches"][0]
                    a=feats[n0]["keypoints"][0,indices[:,0]].cpu().numpy()
                    b=feats[n1]["keypoints"][0,indices[:,1]].cpu().numpy()
                    tmp_cache=cached.with_suffix(".tmp.npz")
                    np.savez_compressed(tmp_cache,a=a,b=b)
                    tmp_cache.replace(cached)
                with np.load(cached) as c:
                    a,b=c["a"],c["b"]
                t0=perf_counter()
                models=hypotheses(a,b)
                ms=(perf_counter()-t0)*1000
                base=models['base15']
                if base is not None:
                    models['joint']=direct_ncc(read(folder/n0),read(folder/n1),base,a,b,prior=True)
                else:
                    models['joint']=None
                models['id']=np.eye(3)
                for key,H in models.items():
                    fallback=H is None
                    if fallback:
                        H=base if base is not None else np.eye(3)
                    writer.writerow(dict(video=video,group=group,pair=path.stem,matches=len(a),method=key,
                                         error_px=score(H,label['matche_pts']),fallback=int(fallback),
                                         ms_candidates=round(ms,4)))
            f.flush()
            del feats
            print(video,len(paths),flush=True)
    tmp.replace(out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=["dev","test"],required=True)
    p.add_argument("--per-video",type=int,default=0)
    p.add_argument("--output",required=True)
    with torch.inference_mode():
        run(p.parse_args())
