"""Run the authors' fine-tuned HomoGAN and cache the 8 flow coefficients."""
import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from ca_data import frames, selected


def model_and_basis():
    root=Path("artifacts/upstream/homogan")
    sys.path.insert(0,str(root.resolve()))
    from model.net import Ms_Transformer
    from model.utils import upsample2d_flow_as
    params=SimpleNamespace(**json.loads((root/"experiments/fine_tuning/params.json").read_text()))
    net=Ms_Transformer(params=params).cuda().eval()
    checkpoint=torch.load("checkpoints/homogan/finetuned.ckpt",map_location="cpu",weights_only=True)
    net.load_state_dict({k.removeprefix("module."):v for k,v in checkpoint["HNet_state_dict"].items()},strict=True)
    # The authors store the same QR flow basis as an h_net buffer and an
    # unregistered output tensor. Use the saved training basis for both.
    diff=(net.basis-net.h_net.basis).abs().max().item()
    print("Max generated versus saved basis difference",diff,flush=True)
    net.basis=net.h_net.basis
    patch_basis=net.basis.view(8,2,*params.crop_size)
    basis=upsample2d_flow_as(patch_basis.clone(),torch.empty(1,1,360,640),if_rate=True)
    return net,params,basis


def read_inputs(path,params):
    image=cv2.resize(cv2.imread(str(path)),(640,360))
    full=(image-np.array([118.93,113.97,102.60]))/np.array([69.85,68.81,72.45])
    gray=full.mean(axis=2)
    p=cv2.resize(gray,tuple(reversed(params.crop_size)))
    return torch.from_numpy(gray).float().cuda(),torch.from_numpy(p).float().cuda()


def run(args):
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    net,params,basis=model_and_basis()
    out=Path(args.output)
    tmp=out.with_suffix(".partial.csv")
    root=Path("outputs/ca_homogan")
    root.mkdir(parents=True,exist_ok=True)
    np.save(root/'basis.npy',basis.permute(2,3,1,0).cpu().numpy())
    checked=False
    with tmp.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=["video","group","pair","method","error_px","ms"])
        writer.writeheader()
        for group,video,paths in selected(args.split,args.per_video):
            data=[(p,np.load(p,allow_pickle=True).item()) for p in paths]
            folder=frames(video,{a[k] for _,a in data for k in ["path1","path2"]})
            dest=root/video
            dest.mkdir(parents=True,exist_ok=True)
            for p,label in data:
                cached=dest/(p.stem+".npz")
                if not cached.exists():
                    inputs=[read_inputs(folder/label[k],params) for k in ["path1","path2"]]
                    full,patch=(torch.stack(t)[None] for t in zip(*inputs))
                    torch.cuda.synchronize()
                    start=perf_counter()
                    feat=torch.cat([net.fea_extra(im) for im in patch.split(1,1)],dim=1)
                    weight=net.h_net(feat).view(8)
                    flow=torch.einsum("b,bchw->hwc",weight,basis)
                    torch.cuda.synchronize()
                    ms=1000*(perf_counter()-start)
                    if not checked:
                        # Validate the inference-only path against the released forward.
                        batch=dict(imgs_gray_full=full,imgs_gray_patch=patch,
                                   pts=torch.zeros((1,4,2),device="cuda"),
                                   start=torch.zeros((1,2,1,1),device="cuda"))
                        ref=net(batch)["flow_f"][0]
                        diff=(ref-flow).abs().max().item()
                        print("Max flow deviation from model.forward",diff,flush=True)
                        if diff>1e-3:
                            raise ValueError("forward mismatch")
                        checked=True
                    temp=cached.with_suffix(".tmp.npz")
                    np.savez(temp,weight=weight.cpu().numpy(),ms=ms)
                    temp.replace(cached)
                with np.load(cached) as c:
                    weight=torch.from_numpy(c['weight']).cuda()
                    ms=c['ms'].item()
                pts=np.array(label["matche_pts"][:6])
                src,dst=pts[:,0],pts[:,1]
                xy=src.astype(int)
                pred=torch.einsum("b,bcn->nc",weight,basis[:,:,xy[:,1],xy[:,0]]).cpu().numpy()
                err=np.linalg.norm(src+pred-dst,axis=1).mean()
                writer.writerow(dict(video=video,group=group,pair=p.stem,method="homogan",
                                     error_px=err,ms=round(ms,3)))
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
