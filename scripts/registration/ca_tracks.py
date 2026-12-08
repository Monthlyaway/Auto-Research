"""Image-guided subpixel refinement of a frozen background-motion prediction."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ca_data import ROOT, read, selected
from ca_update import design, point_error, update


def tracks(ref,target,basis,prior,win):
    points=cv2.goodFeaturesToTrack(ref,2000,.002,6)
    if points is None:
        return np.empty((0,2)),np.empty((0,2))
    src=points[:,0]
    q=src+design(basis,src)@prior
    dest=np.ascontiguousarray(q[:,None,:],dtype=np.float32)
    opts=dict(winSize=(win,win),maxLevel=1,
              criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,25,.005),
              flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    end,ok,e=cv2.calcOpticalFlowPyrLK(ref,target,points,dest,**opts)
    back,ok2,_=cv2.calcOpticalFlowPyrLK(target,ref,end,points.copy(),**opts)
    cycle=np.linalg.norm(points[:,0]-back[:,0],axis=1)
    keep=(ok[:,0]!=0)&(ok2[:,0]!=0)&(cycle<.35)&(e[:,0]<22)
    return src[keep],end[keep,0]


def run(args):
    cv2.setNumThreads(1)
    root=Path("outputs/ca_homogan")
    basis=np.load(root/"basis.npy",mmap_mode='r')
    output=Path(args.output)
    tmp=output.with_suffix(".partial.csv")
    with tmp.open("w") as f:
        cols=["video","group","pair","method","error_px","ms"]
        writer=csv.DictWriter(f,fieldnames=cols)
        writer.writeheader()
        for group,video,paths in selected(args.split,args.per_video):
            for path in paths:
                ann=np.load(path,allow_pickle=True).item()
                pts=np.array(ann['matche_pts'][:6])
                with np.load(root/video/(path.stem+'.npz')) as c:
                    prior=c['weight']
                ref,target=[read(ROOT/'frames'/video/ann[key]) for key in ('path1','path2')]
                def emit(name,w,ms):
                    writer.writerow(dict(video=video,group=group,pair=path.stem,method=name,
                                         error_px=point_error(basis,w,pts),ms=round(ms,4)))
                emit('base',prior,0)
                for win in [9,17,33]:
                    start=perf_counter()
                    a,b=tracks(ref,target,basis,prior,win)
                    track_ms=(perf_counter()-start)*1000
                    for scale in [.35,.75,1.5]:
                        t0=perf_counter()
                        coeff=update(basis,a,b,prior,scale=scale,strength=.05)
                        emit(f'lk{win}_{scale}',coeff,track_ms+(perf_counter()-t0)*1000)
            f.flush()
    tmp.replace(output)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=["dev","test"],required=True)
    p.add_argument("--per-video",type=int,default=0)
    p.add_argument("--output",required=True)
    run(p.parse_args())
