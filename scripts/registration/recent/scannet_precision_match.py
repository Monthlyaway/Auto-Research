"""Save conditional and symmetric precision over the same five-trial ScanNet protocol."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from openloris_office import digest, freeze
from rsvi_romav2 import RoMaV2

OUT=Path("outputs/scannet-precision")
PARENT=Path("outputs/scannet1500-matches/romav2")
ROOT=Path("data/scannet1500")
PRESETS=("fast","turbo","scannet1500")


def run(args):
    src=json.loads((PARENT/"config.json").read_text())
    assert int((PARENT/"complete").read_text())==1500 and src["gpu"]==torch.cuda.get_device_name()
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    assert src["hash"]==digest(Path("checkpoints/modern/hub/checkpoints/romav2.0.1.pt"))
    model=RoMaV2().eval()
    with np.load(ROOT/"test.npz") as z:names=z["name"]
    for preset in PRESETS:
        model.apply_setting(preset)
        assert model.bidirectional==(preset=="scannet1500")
        out=OUT/preset
        out.mkdir(exist_ok=True,parents=True)
        freeze(out/"config.json",dict(parent=src,code=digest(Path(__file__)),preset=preset,budget=5000,nested=500,
            sampling=digest(Path(model.sample.__code__.co_filename)),torch=str(torch.__version__),gpu=torch.cuda.get_device_name()))
        for i,key in enumerate(names):
            dst=out/f"{i:04d}.npz"
            if dst.exists():continue
            old=PARENT/dst.name
            with np.load(old) as z:
                np.testing.assert_array_equal(key,z["key"])
                size,scales,idx,seed=[z[k] for k in ("size","scales","idx","seed")]
                oldpts=(z["p"],z["q"]) if model.bidirectional else ()
            seed=int(seed)
            assert seed==19547+i and len(np.unique(idx))==500
            scene,sub,f1,f2=map(int,key)
            assert sub==0
            directory=ROOT/"scans_test"/f"scene0{scene}_00"/"color"
            files=[str(directory/f"{j}.jpg") for j in (f1,f2)]
            torch.manual_seed(seed)
            torch.cuda.synchronize()
            tic=perf_counter()
            result=model.match(*files)
            pts,_,pa,pb=model.sample(result,5000)
            wh=size*scales[:,None]
            px=model.to_pixel_coordinates(pts,wh[0,1],wh[0,0],wh[1,1],wh[1,0])
            p,q=[v.cpu().numpy()-.5 for v in px]
            if model.bidirectional:
                np.testing.assert_array_equal(p,oldpts[0])
                np.testing.assert_array_equal(q,oldpts[1])
                prec=torch.stack((pa[idx],pb[idx]),dim=1)
            else:
                assert pa.shape==pb.shape==(5000,2)
                precision=torch.stack((pa,pb),dim=1)
                h,w=result["warp_AB"].shape[1:3]
                cols,rows=((pts[:,:2]+1)*pts.new_tensor([w,h])/2-.5).round().long().T
                assert torch.equal(result["precision_AB"][0,rows,cols],precision)
                assert torch.equal(result["warp_AB"][0,rows,cols],pts[:,2:])
                prec=precision[idx]
            prec=prec.float().cpu().numpy()
            torch.cuda.synchronize()
            ms=1000*(perf_counter()-tic)
            assert np.isfinite([p,q]).all() and np.linalg.eigvalsh(prec.astype(float)).min()>0
            tmp=dst.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez_compressed(f,key=key,p=p,q=q,precision=prec,idx=idx,seed=seed,parent_sha=digest(old),match_ms=ms)
            tmp.replace(dst)
            del result
            if i%150==0:print(preset,i,flush=True)
            if args.smoke:break
        if not args.smoke:
            assert len(list(out.glob("????.npz")))==len(names)==1500
            (out/"complete").write_text("1500\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with torch.inference_mode():run(p.parse_args())
