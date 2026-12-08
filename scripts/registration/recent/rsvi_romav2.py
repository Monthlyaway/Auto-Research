"""Cache matched-budget RoMa v2 precise correspondences and local derivatives."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import h5py
import numpy as np
import torch

from rsvi_affines import MatchedJacobians
from rsvi_roma import TumRS, setup_view

sys.path.insert(0,str(Path("artifacts/recent/romav2/source/src").resolve()))
from romav2 import RoMaV2
from romav2.geometry import get_normalized_grid


def run(a):
    hub=Path("checkpoints/modern/hub").resolve()
    torch.hub.set_dir(str(hub))
    with (hub/"checkpoints/romav2.0.1.pt").open("rb") as f:
        weight_sha=file_digest(f,"sha256").hexdigest()
    torch.set_float32_matmul_precision("highest")
    model=RoMaV2(RoMaV2.Cfg(setting="precise")).eval()
    for cam in ("cam1","cam0"):
        view=a.output/"views"/cam
        archive=setup_view(a.data,view,cam,a.sequence)
        for gap in (10,20):
            ds=TumRS(str(view),sequences=[a.sequence],strides=[gap],max_pairs=100)
            assert len(ds)==100
            dest=a.output/f"seq{a.sequence}/{cam}/stride{gap}"
            dest.mkdir(parents=True,exist_ok=True)
            k=ds.K_undist
            focal=k.diagonal()[:2]
            cfg=dict(seq=a.sequence,camera=cam,stride=gap,archive=archive["sha256"],gpu=torch.cuda.get_device_name(),
                     torch=str(torch.__version__),matcher="RoMa v2 precise",hash=weight_sha,budget=500,
                     revision="95c9968145c8906b7b59383258e9f73b02853d89",code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
                     jacobian_sha=sha256(Path(MatchedJacobians.corrected.__code__.co_filename).read_bytes()).hexdigest(),
                     pairs=[[d["id1"],d["id2"]] for d in ds.data])
            with h5py.File(dest/"acs.h5","a") as out:
                text=json.dumps(cfg,sort_keys=True)
                if out.attrs.get("config",text)!=text:
                    raise ValueError(dest)
                out.attrs["config"]=text
                group=out.require_group("acs")
                for i in range(1 if a.smoke else 100):
                    if str(i) in group:
                        continue
                    d=ds[i]
                    seed=912+a.sequence*10000+gap*100+i
                    torch.manual_seed(seed)
                    torch.cuda.synchronize()
                    start=perf_counter()
                    rgb=[cv2.cvtColor(d[key],cv2.COLOR_GRAY2RGB) for key in ("img1_np","img2_np")]
                    pred=model.match(*rgb)
                    matches,overlap,prec_a,prec_b=model.sample(pred,500)
                    p,q=model.to_pixel_coordinates(matches,ds.height,ds.width,ds.height,ds.width)
                    fwd,bwd=pred["warp_AB"][0],pred["warp_BA"][0]
                    assert fwd.shape==bwd.shape
                    grid=get_normalized_grid(1,*fwd.shape[:2])[0]
                    traced=MatchedJacobians(model)
                    traced.warp=torch.cat([torch.cat([grid,fwd],-1),torch.cat([bwd,grid],-1)],dim=1)
                    traced.pts=matches.cpu().numpy()
                    _,jac,forward,fallback=traced.corrected(ds.width,ds.height)
                    acs=np.zeros((500,12),dtype=np.float64)
                    for j,xy in enumerate([p.cpu().numpy(),q.cpu().numpy()]):
                        acs[:,2*j:2*j+2]=(xy-k[:2,2])/focal
                        acs[:,4+j]=xy[:,1]/ds.height-.5
                    acs[:,[6,9,7,10]]=(jac*focal[None,None,:]/focal[None,:,None]).reshape(-1,4)
                    assert np.isfinite(acs).all()
                    torch.cuda.synchronize()
                    ms=(perf_counter()-start)*1000
                    # Scores and precision are only diagnostics for this frozen comparison.
                    extra=out.require_group("diagnostics")
                    if str(i) in extra:
                        del extra[str(i)]
                    item=extra.create_group(str(i))
                    item.create_dataset("overlap",data=overlap.cpu().numpy())
                    if prec_a is not None:
                        item.create_dataset("precision_a",data=prec_a.float().cpu().numpy())
                        item.create_dataset("precision_b",data=prec_b.float().cpu().numpy())
                    if "partial" in out:
                        del out["partial"]
                    entry=out.create_dataset("partial",data=acs,compression="gzip",shuffle=True)
                    entry.attrs.update(dict(id1=d["id1"],id2=d["id2"],ms=ms,seed=seed,
                                            n_forward=int(forward.sum()),inverse_fallbacks=int(fallback.sum())))
                    out.move("partial","acs/"+str(i))
                    out.flush()
                    del traced,pred
                    if i%25==0:
                        print(a.sequence,cam,gap,i,round(ms),flush=True)
                out.attrs["complete"]=len(group)==100
            if a.smoke:
                return


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-romav2"))
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode():
        run(p.parse_args())
