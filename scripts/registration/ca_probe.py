"""Probe a pairwise motion network under known inverse mappings."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from ca_data import frames,selected
from ca_homogan import model_and_basis,read_inputs
from ca_update import point_error,design


def infer(net,params,ref,target):
    patch=torch.stack([torch.from_numpy(cv2.resize(im,(params.crop_size[1],params.crop_size[0]))).cuda()
                       for im in (ref,target)])[None]
    feat=torch.cat([net.fea_extra(im) for im in patch.split(1,1)],dim=1)
    return net.h_net(feat).view(8).cpu().numpy()


def fit_field(B,displacement):
    return np.linalg.lstsq(B.reshape(-1,8),displacement.ravel(),rcond=None)[0]


def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    net,params,basis_gpu=model_and_basis()
    basis=basis_gpu.permute(2,3,1,0).cpu().numpy()
    yy,xx=np.mgrid[:360,:640].astype(np.float32)
    grid=np.stack([xx,yy],axis=-1)
    samples=grid[8::16,8::16].reshape(-1,2)
    B=design(basis,samples)
    root=Path("outputs/ca_homogan")
    out=Path(args.output)
    tmp=out.with_suffix(".partial.csv")
    with tmp.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=["video","group","pair","method","error_px","probe_ms"])
        writer.writeheader()
        for group,video,paths in selected(args.split,args.per_video):
            labels=[(p,np.load(p,allow_pickle=True).item()) for p in paths]
            folder=frames(video,{ann[k] for _,ann in labels for k in ("path1","path2")})
            for p,ann in labels:
                with np.load(root/video/(p.stem+".npz")) as c:
                    prior=c["weight"]
                images=[read_inputs(folder/ann[k],params)[0].cpu().numpy() for k in ("path1","path2")]
                ref,target=images
                start=perf_counter()
                # Convert reverse and mirrored estimates to a forward field in
                # the same basis. Sampling q=x+fwd(x) gives one inverse update.
                backward=infer(net,params,target,ref)
                mapped=samples+B@prior
                Bback=design(basis,mapped)
                keep=((mapped>=0)&(mapped<[639,359])).all(axis=1)
                back_forward=fit_field(B[keep],-(Bback[keep]@backward))
                bidir=(prior+back_forward)/2
                bidir_ms=(perf_counter()-start)*1000
                start=perf_counter()
                flipped=infer(net,params,ref[:,::-1],target[:,::-1])
                reflection=np.array([-1.,1.])
                flip_flow=(design(basis,samples*reflection+[639,0])@flipped)*reflection
                flip_forward=fit_field(B,flip_flow)
                flip=(prior+flip_forward)/2
                flip_ms=(perf_counter()-start)*1000
                start=perf_counter()
                # Predict the residual motion after warping the target by the
                # initial field, then compose corrections at their coordinates.
                mapping=grid+basis@prior
                aligned=cv2.remap(target,mapping,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
                residual=infer(net,params,ref,aligned)
                # If aligned(x+u) matches ref(x), target lies at warp(x+u).
                u=B@residual
                refined=fit_field(B,u+design(basis,samples+u)@prior)
                res_ms=(perf_counter()-start)*1000
                configs=[("base",prior,0),("reverse_avg",bidir,bidir_ms),("flip_avg",flip,flip_ms),
                         ("residual",refined,res_ms),("half_residual",(prior+refined)/2,res_ms),
                         ("three_view",(prior+back_forward+flip_forward)/3,bidir_ms+flip_ms)]
                pts=np.array(ann['matche_pts'][:6])
                for method,w,ms in configs:
                    writer.writerow(dict(group=group,video=video,pair=p.stem,method=method,
                                         error_px=point_error(basis,w,pts),probe_ms=round(ms,3)))
            f.flush()
            print(video,len(paths),flush=True)
    tmp.replace(out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=["dev","test"],required=True)
    p.add_argument("--per-video",type=int,default=0)
    p.add_argument("--output",required=True)
    with torch.inference_mode():
        run(p.parse_args())
