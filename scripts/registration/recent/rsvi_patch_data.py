"""Materialize fixed sparse grayscale patches independently of dense supervision."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import h5py
import numpy as np

from rsvi_roma import TumRS,setup_view


def encode_patches(images,points,jac):
    size=24
    yy,xx=np.mgrid[:size,:size].astype(np.float32)-(size-1)/2
    offsets=np.stack((xx,yy),axis=-1)
    target_offsets=np.einsum("nij,hwj->nhwi",jac.astype(np.float32),offsets)
    result=np.empty((len(jac),4,size,size),np.uint8)
    for j,(im,pts,delta) in enumerate(zip(images,points,(offsets[None],target_offsets),strict=True)):
        for k,step in enumerate((1.,2.)):
            if len(pts):
                uv=(pts.astype(np.float32)[:,None,None,:]+step*delta).reshape(-1,size,2)
                result[:,2*j+k]=cv2.remap(im,uv,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101).reshape(-1,size,size)
    return result


def run(a):
    view=a.output/"views/cam1"
    setup_view(a.data,view,"cam1",a.sequence)
    for gap in (10,20):
        tag=f"seq{a.sequence}/cam1/stride{gap}"
        ds=TumRS(str(view),sequences=[a.sequence],strides=[gap],max_pairs=100)
        out=a.output/tag
        out.mkdir(parents=True,exist_ok=True)
        focal=ds.K_undist.diagonal()[:2]
        with h5py.File(a.input/tag/"acs.h5") as h:
            cfg=json.loads(h.attrs["config"])
            assert h.attrs["complete"] and len(cfg["pairs"])==100
            meta=dict(extractor=cfg,source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),opencv=cv2.__version__,
                      focal=focal.tolist(),k=ds.K_undist.tolist(),dist=ds.dist.tolist(),k_dist=ds.K_dist.tolist())
            path=out/"config.json"
            if path.exists() and json.loads(path.read_text())!=meta:raise ValueError(path)
            path.write_text(json.dumps(meta,indent=2)+"\n")
            for i,ids in enumerate(cfg["pairs"][:1] if a.smoke else cfg["pairs"]):
                path=out/f"{i:03d}.npz"
                if path.exists():continue
                entry=h["acs"][str(i)]
                assert ids==[entry.attrs["id1"],entry.attrs["id2"]]==[ds.data[i]["id1"],ds.data[i]["id2"]]
                ac=entry[:]
                data=ds[i]
                points=[ac[:,2*j:2*j+2]*focal+ds.K_undist[:2,2] for j in (0,1)]
                jac=ac[:,[6,9,7,10]].reshape(-1,2,2)*focal[None,:,None]/focal[None,None,:]
                tic=perf_counter()
                patches=encode_patches((data["img1_np"],data["img2_np"]),points,jac)
                ms=(perf_counter()-tic)*1000
                tmp=path.with_suffix(".partial")
                with tmp.open("wb") as f:np.savez(f,ids=ids,patches=patches,jac=jac.astype(np.float32),xy=ac[:,:4],extract_ms=ms)
                tmp.replace(path)
                if i%25==0:print(tag,i,patches.shape,round(ms,2),flush=True)
        if a.smoke:return
        (out/"complete").write_text("100\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--input",type=Path,default=Path("outputs/rsvi-loma"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-student-input"))
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
