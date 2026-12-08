"""Dense flow as a correspondence source for real-video homography estimation."""
import argparse
import csv
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torchvision.models.optical_flow import raft_large, Raft_Large_Weights

from ca_data import ROOT, frames, selected, score
from evaluate import robust


def color(path):
    return cv2.cvtColor(cv2.resize(cv2.imread(str(path)),(640,360)),cv2.COLOR_BGR2RGB)


def samples(im):
    h,w=im.shape[:2]
    y,x=np.mgrid[6:h:8,6:w:8]
    grid=np.column_stack([x.ravel(),y.ravel()]).astype(np.int32)
    corners=cv2.goodFeaturesToTrack(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),
                                    maxCorners=2000,qualityLevel=.002,minDistance=6)
    corner_pts=np.empty((0,2),np.int32) if corners is None else corners[:,0].astype(np.int32)
    return grid,corner_pts


def run(args):
    os.environ.setdefault("TORCH_HOME",str(Path("checkpoints").resolve()))
    weights=Raft_Large_Weights.C_T_SKHT_V2
    model=raft_large(weights=weights).eval().cuda()
    preprocess=weights.transforms()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    output=Path(args.output)
    temp=output.with_suffix(".partial.csv")
    with temp.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=["video","group","pair","method","error_px","flow_ms","fit_ms","fallback"])
        writer.writeheader()
        for group,video,paths in selected(args.split,args.per_video):
            data=[(p,np.load(p,allow_pickle=True).item()) for p in paths]
            folder=frames(video,{a[k] for _,a in data for k in ["path1","path2"]})
            dest=Path("outputs/ca_flow")/video
            dest.mkdir(parents=True,exist_ok=True)
            for p,label in data:
                cached=dest/(p.stem+".npz")
                if not cached.exists():
                    imgs=[color(folder/label[k]) for k in ["path1","path2"]]
                    ts=[torch.from_numpy(im).permute(2,0,1)[None].cuda() for im in imgs]
                    ts=preprocess(*ts)
                    torch.cuda.synchronize()
                    start=perf_counter()
                    flow=model(*ts,num_flow_updates=12)[-1][0].permute(1,2,0).cpu().numpy()
                    ms=(perf_counter()-start)*1000
                    a0,a1=samples(imgs[0])
                    b0=a0+flow[a0[:,1],a0[:,0]]
                    b1=a1+flow[a1[:,1],a1[:,0]]
                    tmp=cached.with_suffix(".tmp.npz")
                    np.savez_compressed(tmp,g0=a0,g1=b0,t0=a1,t1=b1,ms=ms)
                    tmp.replace(cached)
                with np.load(cached) as c:
                    for key in ['g','t']:
                        pts=c[key+'0']; end=c[key+'1']
                        ms=c['ms'].item()
                        for th in [.5,1.,2.]:
                            start=perf_counter()
                            H=robust(pts,end,th)
                            fit_ms=(perf_counter()-start)*1000
                            fallback=H is None
                            H=np.eye(3) if fallback else H
                            writer.writerow(dict(video=video,group=group,pair=p.stem,method=f"{key}{th}",
                                                 flow_ms=round(ms,3),fit_ms=round(fit_ms,3),
                                                 error_px=score(H,label['matche_pts']),fallback=int(fallback)))
            f.flush()
            print(video,len(paths),flush=True)
    temp.replace(output)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=["dev","test"],required=True)
    p.add_argument("--per-video",type=int,default=0)
    p.add_argument("--output",required=True)
    with torch.inference_mode():
        run(p.parse_args())
