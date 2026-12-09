"""Cache frozen RoMa v2 predictions on unresized OpenLORIS color pairs."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from openloris_office import digest, freeze
from rsvi_romav2 import RoMaV2


def run(a):
    seq=f"office1-{a.sequence}"
    folder=a.output/seq
    cfg=json.loads((folder/"selection.json").read_text())
    hub=Path("checkpoints/modern/hub").resolve()
    torch.hub.set_dir(str(hub))
    torch.set_float32_matmul_precision("highest")
    model=RoMaV2(RoMaV2.Cfg(setting="precise")).eval()
    freeze(folder/"match-config.json",dict(revision="95c9968145c8906b7b59383258e9f73b02853d89",settings="precise",
        weight_sha=digest(hub/"checkpoints/romav2.0.1.pt"),selection_sha=digest(folder/"selection.json"),gpu=torch.cuda.get_device_name(),
        code_sha=digest(Path(__file__)),torch=str(torch.__version__),opencv=cv2.__version__,matches=5000))
    w,h=cfg["size"]
    for i,pair in enumerate(cfg["pairs"][:1] if a.smoke else cfg["pairs"]):
        out=folder/f"{i:03d}.npz"
        if out.exists(): continue
        paths=[a.data/seq/name for name in pair["images"]]
        rgb=[cv2.cvtColor(cv2.imread(str(p),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB) for p in paths]
        assert all(im.shape==(h,w,3) for im in rgb)
        seed=91023+10000*a.sequence+i
        torch.manual_seed(seed)
        torch.cuda.synchronize()
        tick=perf_counter()
        pred=model.match(*rgb)
        xy,overlap,_,_=model.sample(pred,5000)
        p,q=model.to_pixel_coordinates(xy,h,w,h,w)
        torch.cuda.synchronize()
        elapsed=(perf_counter()-tick)*1000
        pix=torch.cat((p,q),dim=-1).cpu().numpy()-.5
        assert pix.shape==(5000,4) and np.isfinite(pix).all()
        tmp=out.with_suffix(".partial")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream,pixels=pix,overlap=overlap.cpu().numpy(),images=pair["images"],
                            png_sha=[digest(p) for p in paths],seed=seed,match_ms=elapsed)
        tmp.replace(out)
        if i%32==0: print(seq,i,round(elapsed,1),flush=True)
    if not a.smoke:
        assert len(list(folder.glob("???.npz")))==len(cfg["pairs"])==256
        (folder/"match.complete").write_text("256\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",required=True,type=int,choices=range(1,8))
    p.add_argument("--data",type=Path,default=Path("outputs/openloris-peer-color"))
    p.add_argument("--output",type=Path,default=Path("outputs/openloris-rs"))
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode():
        run(p.parse_args())
