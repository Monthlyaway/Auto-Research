"""Compare residual prediction and local tracks, with a learned coplanarity mask."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from ca_data import frames, selected, read
from ca_homogan import model_and_basis, read_inputs
from ca_probe import fit_field, infer
from ca_tracks import tracks
from ca_update import design, point_error, update


def evaluate(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    net,params,basis_gpu=model_and_basis()
    basis=basis_gpu.permute(2,3,1,0).cpu().numpy()
    from model.net import gen_basis
    from model.utils import upsample2d_flow_as
    # Companion baseline using the exact installed-runtime QR basis from stock code.
    native=gen_basis(*params.crop_size).reshape(8,2,*params.crop_size)
    native=upsample2d_flow_as(native,torch.empty(1,1,360,640),if_rate=True).permute(2,3,1,0).cpu().numpy()
    root=Path("outputs/ca_homogan")
    y,x=np.mgrid[:360,:640].astype(np.float32)
    grid=np.stack([x,y],axis=-1)
    points=grid[8::16,8::16].reshape(-1,2)
    B=design(basis,points)
    tmp=Path(args.output).with_suffix(".partial.csv")
    with tmp.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=["video","group","pair","method","error_px","extra_ms"])
        writer.writeheader()
        for group,video,paths in selected(args.split,args.per_video):
            records=[(p,np.load(p,allow_pickle=True).item()) for p in paths]
            folder=frames(video,{ann[k] for _,ann in records for k in ("path1","path2")})
            for path,ann in records:
                with np.load(root/video/(path.stem+".npz")) as c:
                    prior=c["weight"]
                pts=np.array(ann['matche_pts'][:6])
                def emit(name,w,ms=0,field=basis):
                    writer.writerow(dict(group=group,video=video,pair=path.stem,method=name,
                                         error_px=point_error(field,w,pts),extra_ms=round(ms,4)))
                emit('native',prior,field=native)
                emit('base',prior)
                inputs=[read_inputs(folder/ann[k],params) for k in ("path1","path2")]
                full,patch=(torch.stack(t)[None] for t in zip(*inputs))
                ref,target=full[0].cpu().numpy()
                images=[read(folder/ann[k]) for k in ("path1","path2")]
                t0=perf_counter()
                mapping=grid+basis@prior
                aligned=cv2.remap(target,mapping,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
                residual=infer(net,params,ref,aligned)
                u=B@residual
                refined=fit_field(B,u+design(basis,points+u)@prior)
                residual_ms=(perf_counter()-t0)*1000
                emit('residual',refined,residual_ms)
                t0=perf_counter()
                a,b=tracks(*images,basis,prior,17)
                track_ms=(perf_counter()-t0)*1000
                t0=perf_counter()
                coeff=update(basis,a,b,prior,scale=.75,strength=.05)
                emit('lk',coeff,track_ms+(perf_counter()-t0)*1000)
                t0=perf_counter()
                refined_lk=update(basis,a,b,refined,scale=.75,strength=.05)
                ms=residual_ms+track_ms+(perf_counter()-t0)*1000
                emit('res_lk',refined_lk,ms)
                # Obtain the source coplanarity map used in the authors' training
                # loss. This full forward is charged separately from the prior.
                t0=perf_counter()
                batch=dict(imgs_gray_full=full,imgs_gray_patch=patch,
                           pts=torch.zeros((1,4,2),device="cuda"),
                           start=torch.zeros((1,2,1,1),device="cuda"))
                mask=net(batch)["img1_patch_mask"][0,0].cpu().numpy()
                mask=cv2.resize(mask,(640,360))
                if len(a):
                    xy=np.rint(a).astype(int)
                    prob=mask[xy[:,1],xy[:,0]]
                    rank=np.argsort(np.argsort(prob))/max(1,len(prob)-1)
                    weights=(.1+rank**2)/(.1+1/3)
                else:
                    weights=np.array([])
                mask_ms=(perf_counter()-t0)*1000
                for name,w,initial_ms in [('mask_lk',prior,0),('res_mask_lk',refined,residual_ms)]:
                    t0=perf_counter()
                    result=update(basis,a,b,w,scale=.75,strength=.05,depth=weights)
                    emit(name,result,initial_ms+track_ms+mask_ms+(perf_counter()-t0)*1000)
            f.flush()
            print(video,len(paths),flush=True)
    tmp.replace(args.output)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=["dev","test"],required=True)
    p.add_argument("--per-video",type=int,default=0)
    p.add_argument("--output",required=True)
    with torch.inference_mode():
        evaluate(p.parse_args())
