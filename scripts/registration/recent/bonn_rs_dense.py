"""Build native bidirectional RoMa v2 measurements on the frozen Bonn pose pairs."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from bonn_geometry import K, rgb
from bonn_row_time import sensor_rows
from fetch_bonn import DYNAMIC
from rsvi_romav2 import MatchedJacobians, RoMaV2, get_normalized_grid


def prepare(a):
    from bonn_rs_pose import choose_pairs, digest
    root=a.data/("rgbd_bonn_"+a.sequence)
    images=set()
    for gap in (10,20):
        n,pairs=choose_pairs(root,gap)
        data=dict(sequence=a.sequence,gap=gap,archive=(root/".ready").read_text().strip(),pose_sha=digest(root/"groundtruth.txt"),
                  eligible=n,pairs=pairs)
        folder=a.output/a.sequence/f"stride{gap}"
        folder.mkdir(exist_ok=True,parents=True)
        path=folder/"selection.json"
        if path.exists() and json.loads(path.read_text())!=data:raise ValueError(path)
        path.write_text(json.dumps(data,indent=2)+"\n")
        for pair in pairs:
            for name in pair["images"]:
                p=Path(name)
                assert len(p.parts)==2 and p.parts[0]=="rgb" and p.suffix==".png" and (root/p).is_file()
                images.add(root.name+"/"+name)
    (a.output/a.sequence/"images.txt").write_text("\n".join(sorted(images))+"\n")


def extract(a):
    hub=Path("checkpoints/modern/hub").resolve()
    torch.hub.set_dir(str(hub))
    torch.set_float32_matmul_precision("highest")
    with (hub/"checkpoints/romav2.0.1.pt").open("rb") as f: model_sha=file_digest(f,"sha256").hexdigest()
    model=RoMaV2(RoMaV2.Cfg(setting="precise")).eval()
    focal=K.diagonal()[:2]
    root=a.data/("rgbd_bonn_"+a.sequence)
    for gap in (10,20):
        folder=a.output/a.sequence/f"stride{gap}"
        manifest=folder/"selection.json"
        pairs=json.loads(manifest.read_text())["pairs"]
        cfg=dict(source=sha256(Path(__file__).read_bytes()).hexdigest(),split_sha=sha256(manifest.read_bytes()).hexdigest(),
            matcher="RoMa v2 precise",weight_sha=model_sha,revision="95c9968145c8906b7b59383258e9f73b02853d89",
            jacobian_sha=sha256(Path(MatchedJacobians.corrected.__code__.co_filename).read_bytes()).hexdigest(),
            gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),opencv=cv2.__version__,budget=500)
        cfg_path=folder/"match-config.json"
        if cfg_path.exists() and json.loads(cfg_path.read_text())!=cfg:raise ValueError(cfg_path)
        cfg_path.write_text(json.dumps(cfg,indent=2)+"\n")
        for i,info in enumerate(pairs[:1] if a.smoke else pairs):
            dest=folder/f"{i:03d}.npz"
            if dest.exists():continue
            seed=912+int.from_bytes(sha256(a.sequence.encode()).digest()[:3],"big")+gap*100+i
            torch.manual_seed(seed)
            torch.cuda.synchronize()
            tic=perf_counter()
            imgs=[cv2.cvtColor(rgb(root/s),cv2.COLOR_BGR2RGB) for s in info["images"]]
            pred=model.match(*imgs)
            matches,overlap,_,_=model.sample(pred,500)
            p,q=model.to_pixel_coordinates(matches,480,640,480,640)
            p,q=p.cpu().numpy(),q.cpu().numpy()
            fwd,bwd=pred["warp_AB"][0],pred["warp_BA"][0]
            grid=get_normalized_grid(1,*fwd.shape[:2])[0]
            traced=MatchedJacobians(model)
            traced.warp=torch.cat([torch.cat([grid,fwd],-1),torch.cat([bwd,grid],-1)],dim=1)
            traced.pts=matches.cpu().numpy()
            _,jac,forward,fallback=traced.corrected(640,480)
            acs=np.zeros((len(p),12))
            for j,xy in enumerate((p,q)):
                acs[:,2*j:2*j+2]=(xy-K[:2,2])/focal
                acs[:,4+j]=xy[:,1]/480-.5
            acs[:,[6,9,7,10]]=(jac*focal[None,None,:]/focal[None,:,None]).reshape(-1,4)
            tau=(np.column_stack((sensor_rows(p),sensor_rows(q))).astype(float)-239.5)/480
            assert len(p)==500 and np.isfinite(acs).all() and np.isfinite(tau).all()
            torch.cuda.synchronize()
            ms=(perf_counter()-tic)*1000
            tmp=dest.with_suffix(".partial")
            with tmp.open("wb") as stream:
                np.savez_compressed(stream,acs=acs,tau=tau,confidence=overlap.cpu().numpy(),ms=ms,available=len(p),
                    seed=seed,source=info["source"],target=info["target"],n_forward=int(forward.sum()),n_fallback=int(fallback.sum()))
            tmp.replace(dest)
            if i%25==0:print(a.sequence,gap,i,round(ms),flush=True)
        if a.smoke:return
        (folder/"match.complete").write_text(str(len(pairs))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["prepare","match"])
    p.add_argument("--sequence",choices=["static_close_far","static",*DYNAMIC],required=True)
    p.add_argument("--data",type=Path,default=Path("data/bonn"))
    p.add_argument("--output",type=Path,default=Path("outputs/bonn-rs-romav2"))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if a.stage=="prepare":prepare(a)
    else:
        with torch.inference_mode():extract(a)
