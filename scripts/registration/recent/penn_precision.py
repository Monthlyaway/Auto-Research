"""Replay identical dense predictions and recover their covariance and affine observations."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from openloris_office import digest,freeze
from penn_camera import GAPS,SEQUENCES,SENSORS,SIZE
from rsvi_affines import MatchedJacobians
from rsvi_romav2 import RoMaV2,get_normalized_grid


def run(a):
    tag=Path(a.sensor)/a.sequence
    src=Path("outputs/penn-matches")/tag
    imgs=Path("outputs/penn-replay-frames")/tag
    dest=Path("outputs/penn-precision")/tag
    dest.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((src/"config.json").read_text())
    assert int((src/"complete").read_text())==288 and cfg["gpu"]==torch.cuda.get_device_name()
    assert json.loads((imgs/"selection.json").read_text())==cfg["selection"]
    hub=Path("checkpoints/modern/hub")
    torch.hub.set_dir(str(hub.resolve()))
    torch.set_float32_matmul_precision("highest")
    net=RoMaV2(RoMaV2.Cfg(setting="precise")).eval()
    assert digest(hub/"checkpoints/romav2.0.1.pt")==cfg["weights"]
    freeze(dest/"config.json",dict(parent=cfg,source=digest(Path(__file__)),affine=digest(Path(MatchedJacobians.corrected.__code__.co_filename)),
                                  sampling_source=digest(Path(net.sample.__code__.co_filename)),torch=str(torch.__version__)))
    @lru_cache(maxsize=8)
    def image(i):
        img=cv2.imread(str(imgs/f"{i:06d}.png"))
        assert img.shape==(SIZE,SIZE,3)
        return cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    for i in cfg["selection"]["anchors"]:
        for gap in GAPS:
            path=src/f"{i:06d}_{gap:02d}.npz"
            out=dest/path.name
            if out.exists():continue
            with np.load(path) as z:
                seed=int(z["seed"])
                idx=z["idx"]
                p,q=z["p"],z["q"]
            images=[image(f) for f in (i,i+gap)]
            torch.manual_seed(seed)
            torch.cuda.synchronize()
            tic=perf_counter()
            field=net.match(*images)
            pts,_,a_prec,b_prec=net.sample(field,5000)
            pixel=net.to_pixel_coordinates(pts,SIZE,SIZE,SIZE,SIZE)
            for current,archived in zip(pixel,(p,q),strict=True):
                np.testing.assert_array_equal(current.cpu().numpy()-.5,archived)
            torch.cuda.synchronize()
            matched=perf_counter()
            ab,ba=field["warp_AB"][0],field["warp_BA"][0]
            grid=get_normalized_grid(1,*ab.shape[:2])[0]
            tr=MatchedJacobians(net)
            tr.warp=torch.cat((torch.cat((grid,ab),-1),torch.cat((ba,grid),-1)),dim=1)
            tr.pts=pts[idx].cpu().numpy()
            _,jac,forward,fallback=tr.corrected(SIZE,SIZE)
            prec=torch.stack((a_prec[idx],b_prec[idx]),dim=1).float().cpu().numpy()
            torch.cuda.synchronize()
            extra=1000*(perf_counter()-matched)
            assert np.isfinite(jac).all() and np.linalg.eigvalsh(prec.astype(float)).min()>0
            tmp=out.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez_compressed(f,idx=idx,precision=prec,jac=jac,forward=forward,fallback=fallback,
                    parent_sha=digest(path),match_ms=1000*(matched-tic),aux_ms=extra)
            tmp.replace(out)
            del tr,field,ab,ba
            if a.smoke:
                print("Exact replay",tag,i,gap,len(p),flush=True)
                return
    assert len(list(dest.glob("??????_??.npz")))==288
    (dest/"complete").write_text("288\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("sensor",choices=SENSORS)
    p.add_argument("sequence",choices=SEQUENCES)
    p.add_argument("--smoke",action="store_true")
    torch.set_num_threads(2);cv2.setNumThreads(1)
    with torch.inference_mode():run(p.parse_args())
