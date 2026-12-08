"""Sample pinned monocular optical-axis depth at the archived RoMa matches."""
import argparse
from functools import lru_cache
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import h5py
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from rsvi_roma import TumRS, setup_view
from tum_madpose_inputs import depth_map


def run(a):
    weights = Path("checkpoints/depth-anything-v2-indoor-large")
    with (weights/"model.safetensors").open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    proc = AutoImageProcessor.from_pretrained(weights,use_fast=False,local_files_only=True)
    model = AutoModelForDepthEstimation.from_pretrained(weights,local_files_only=True).cuda().eval()
    for cam in ("cam1","cam0"):
        view = a.output/"views"/cam
        manifest = setup_view(a.data,view,cam,a.sequence)
        for gap in (10,20):
            tag = f"seq{a.sequence}/{cam}/stride{gap}"
            ds = TumRS(str(view),sequences=[a.sequence],strides=[gap],max_pairs=100)
            @lru_cache(32)
            def predict(path):
                begin = perf_counter()
                img = cv2.cvtColor(ds._load_and_undistort(path),cv2.COLOR_GRAY2BGR)
                z = depth_map(img,proc,model,"cuda")
                return z,(perf_counter()-begin)*1000
            folder = a.output/tag
            folder.mkdir(parents=True,exist_ok=True)
            cache_path = a.matches/tag/"acs.h5"
            with h5py.File(cache_path,"r") as cache:
                assert cache.attrs["complete"] and len(cache["acs"])==len(ds)==100
                cfg = dict(weights=digest,revision="d2fc6a93601aabb1139a3bf0ebfcb4e89c67817f",
                           archive=manifest["sha256"],gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                           code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),depth_function_sha=sha256(Path(depth_map.__code__.co_filename).read_bytes()).hexdigest(),
                           sample="nearest rectified source pixel, subtract 0.5 from RoMa edge coordinates",
                           matches=json.loads(cache.attrs["config"]))
                meta = folder/"config.json"
                if meta.is_file() and json.loads(meta.read_text())!=cfg:
                    raise ValueError(meta)
                meta.write_text(json.dumps(cfg,indent=2)+"\n")
                for i,d in enumerate(ds.data[:1] if a.smoke else ds.data):
                    out = folder/f"{i:03d}.npz"
                    if out.exists():
                        continue
                    entry = cache["acs"][str(i)]
                    ids = [d["id1"],d["id2"]]
                    assert ids==[entry.attrs["id1"],entry.attrs["id2"]]==cfg["matches"]["pairs"][i]
                    xy = entry[:,:2]*ds.K_undist.diagonal()[:2]+ds.K_undist[:2,2]-.5
                    x,y = np.rint(xy).astype(int).T
                    z, ms = predict(d["img_path1"])
                    inside = (x>=0)&(x<ds.width)&(y>=0)&(y<ds.height)
                    values = np.full(len(x),np.nan)
                    values[inside] = z[y[inside],x[inside]]
                    pending = out.with_suffix(".partial")
                    with pending.open("wb") as stream:
                        np.savez_compressed(stream,depth=values,ids=ids,ms=ms,point_sha=sha256(entry[:,:6].tobytes()).hexdigest())
                    pending.replace(out)
                    if i%25==0:
                        print(tag,i,int(inside.sum()),round(ms),flush=True)
            if a.smoke:
                return


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--matches",type=Path,default=Path("outputs/rsvi-roma"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-depth"))
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode():
        run(p.parse_args())
