"""Cache cheap XFeat proposals and query RoMa v2 only on train/development recordings."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

from openloris_office import freeze,digest
from rsvi_patch_data import encode_patches
from rsvi_roma import TumRS, setup_view
from rsvi_target_swap import RoMaV2, query, to_normalized, to_pixel

XFEAT=Path("artifacts/upstream/xfeat")
sys.path.insert(0,str(XFEAT.resolve()))
from modules.xfeat import XFeat

ROOT=Path("outputs/stage3-xfeat")


def proposals(net,images,seed):
    p,q=net.match_xfeat(*(im[...,None] for im in images),top_k=4096,min_cossim=-1)
    idx=np.sort(np.random.default_rng(seed).choice(len(p),min(500,len(p)),replace=False))
    return p[idx].astype(np.float32),q[idx].astype(np.float32),len(p)


def extract(seq,smoke):
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    torch.set_float32_matmul_precision("highest")
    net=XFeat(top_k=4096).eval()
    teacher=RoMaV2(RoMaV2.Cfg(setting="precise")).eval() if seq<=5 else None
    root=Path("data/tum-rsvi")
    view=ROOT/"views/cam1"
    setup_view(root,view,"cam1",seq)
    for gap in (10,20):
        ds=TumRS(str(view),sequences=[seq],strides=[gap],max_pairs=100)
        out=ROOT/f"seq{seq}/cam1/stride{gap}"
        out.mkdir(parents=True,exist_ok=True)
        k=ds.K_undist
        pairs=[[item["id1"],item["id2"]] for item in ds.data]
        meta=dict(source=digest(Path(__file__)),patch=digest(Path(encode_patches.__code__.co_filename)),
            xfeat_revision="e92685f57f8318b18725c5c8c0bd28c7fe188d9a",xfeat_weights=digest(XFEAT/"weights/xfeat.pt"),
            teacher=digest(Path("checkpoints/modern/hub/checkpoints/romav2.0.1.pt")) if teacher is not None else None,
            preset="precise" if teacher is not None else None,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
            k=k.tolist(),k_dist=ds.K_dist.tolist(),dist=ds.dist.tolist(),pairs=pairs,focal=k.diagonal()[:2].tolist(),
            train=[1,2,3],validation=[4,5],test=[6,7,8,9,10],seed="912+sequence*10000+gap*100+i",
            detector=4096,budget=500,affine="identity",cap_radius_px=5,overlap=.5)
        freeze(out/"config.json",meta)
        for i,(ids,item) in enumerate(zip(pairs,ds.data,strict=True)):
            file=out/f"{i:03d}.npz"
            if file.exists():
                if smoke:return
                continue
            seed=912+seq*10000+gap*100+i
            torch.manual_seed(seed)
            tic=perf_counter()
            images=[ds._load_and_undistort(item["img_path"+str(j)]) for j in (1,2)]
            read=perf_counter()
            p,q,total=proposals(net,images,seed)
            torch.cuda.synchronize()
            matched=perf_counter()
            jac=np.tile(np.eye(2,dtype=np.float32),(len(p),1,1))
            patches=encode_patches(images,(p,q),jac)
            extracted=perf_counter()
            values=dict(ids=ids,p=p,q=q,total=total,patches=patches,decode_ms=1000*(read-tic),
                        match_ms=1000*(matched-read),patch_ms=1000*(extracted-matched))
            if teacher is not None:
                field=teacher.match(*[cv2.cvtColor(im,cv2.COLOR_GRAY2RGB) for im in images])
                uv=to_normalized(torch.from_numpy(p+.5).cuda(),H=ds.height,W=ds.width)
                target=to_pixel(query(field["warp_AB"],uv),H=ds.height,W=ds.width).cpu().numpy()-.5
                prob=query(field["overlap_AB"],uv)[:,0].cpu().numpy()
                assert np.isfinite(target).all() and np.isfinite(prob).all()
                values.update(target=target,overlap=prob)
            tmp=file.with_suffix(".partial")
            with tmp.open("wb") as f:np.savez(f,**values)
            tmp.replace(file)
            if smoke:
                print("smoke",seq,i,total,len(p),flush=True)
                return
        assert len(list(out.glob("???.npz")))==len(pairs)==100
        (out/"complete").write_text("100\n")
        print(seq,gap,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",required=True,type=int,choices=range(1,11))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode():extract(a.sequence,a.smoke)
