"""Sample one forward RoMa v2 field at fixed sparse and dense source points."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as F

from rsvi_romav2 import RoMaV2
from romav2.geometry import get_normalized_grid, to_normalized, to_pixel
from rsvi_roma import TumRS, setup_view


def query(field, coords):
    assert field.ndim==4 and field.shape[0]==1 and coords.ndim==2 and coords.shape[1]==2
    if not len(coords):
        return field.new_empty((0,field.shape[-1]))
    vec=F.grid_sample(field.permute(0,3,1,2),coords[None,None],mode="bilinear",
                      padding_mode="border",align_corners=False)
    return vec[0,:,0].T


def run(a):
    hub=Path("checkpoints/modern/hub").resolve()
    torch.hub.set_dir(str(hub))
    torch.set_float32_matmul_precision("highest")
    model=RoMaV2(RoMaV2.Cfg(setting="precise")).eval()
    device=next(model.parameters()).device
    grid=get_normalized_grid(1,19,23,overload_device=device)
    probe=grid[0,1:-1:3,1:-1:4].reshape(-1,2)+.0017
    torch.testing.assert_close(query(grid,probe),probe,rtol=0,atol=3e-6)
    with (hub/"checkpoints/romav2.0.1.pt").open("rb") as f: weight=file_digest(f,"sha256").hexdigest()
    cam="cam1"
    view=a.output/"views"/cam
    setup_view(a.data,view,cam,a.sequence)
    for gap in (10,20):
        ds=TumRS(str(view),sequences=[a.sequence],strides=[gap],max_pairs=100)
        k=ds.K_undist
        fxy=k.diagonal()[:2]
        tag=f"seq{a.sequence}/{cam}/stride{gap}"
        out=a.output/tag
        out.mkdir(parents=True,exist_ok=True)
        with h5py.File(a.sparse/tag/"acs.h5") as sparse, h5py.File(a.dense/tag/"acs.h5") as dense:
            sc,dc=[json.loads(h.attrs["config"]) for h in (sparse,dense)]
            assert sc["pairs"]==dc["pairs"] and sparse.attrs["complete"] and dense.attrs["complete"]
            cfg=dict(sparse=sc,dense=dc,source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
                     gpu=torch.cuda.get_device_name(),weight_sha=weight,torch=str(torch.__version__),
                     interpolation="bilinear/border/align_corners_false",gate_overlap=.5,gate_px=5.)
            assert weight==dc["hash"]
            path=out/"config.json"
            if path.exists() and json.loads(path.read_text())!=cfg: raise ValueError(path)
            path.write_text(json.dumps(cfg,indent=2)+"\n")
            for i,ids in enumerate(sc["pairs"][:1] if a.smoke else sc["pairs"]):
                file=out/f"{i:03d}.npz"
                if file.exists(): continue
                entries=[h["acs"][str(i)] for h in (sparse,dense)]
                assert all([e.attrs["id1"],e.attrs["id2"]]==ids for e in entries)
                data=ds[i]
                assert [data["id1"],data["id2"]]==ids
                imgs=[cv2.cvtColor(data[v],cv2.COLOR_GRAY2RGB) for v in ("img1_np","img2_np")]
                torch.manual_seed(912+a.sequence*10000+gap*100+i)
                torch.cuda.synchronize()
                tic=perf_counter()
                pred=model.match(*imgs)
                result={}
                for label,entry in zip(("sparse","dense"),entries,strict=True):
                    xy=entry[:,:4]
                    pix=xy[:,:2]*fxy+k[:2,2]
                    coords=to_normalized(torch.as_tensor(pix,dtype=torch.float32,device=device),H=ds.height,W=ds.width)
                    target=to_pixel(query(pred["warp_AB"],coords),H=ds.height,W=ds.width).cpu().numpy()
                    overlap=query(pred["overlap_AB"],coords)[:,0].cpu().numpy()
                    assert np.isfinite(target).all() and np.isfinite(overlap).all()
                    result.update({label+"_original":xy,label+"_target":(target-k[:2,2])/fxy,
                                   label+"_overlap":overlap,label+"_original_match_ms":entry.attrs["ms"]})
                torch.cuda.synchronize()
                result.update(ids=ids,ms=(perf_counter()-tic)*1e3)
                tmp=file.with_suffix(".partial")
                with tmp.open("wb") as f:np.savez_compressed(f,**result)
                tmp.replace(file)
                if i%25==0: print(tag,i,round(result["ms"]),flush=True)
        if a.smoke: return
        (out/"complete").write_text("100\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--sparse",type=Path,default=Path("outputs/rsvi-loma"))
    p.add_argument("--dense",type=Path,default=Path("outputs/rsvi-romav2"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-target-swap"))
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode(): run(p.parse_args())
