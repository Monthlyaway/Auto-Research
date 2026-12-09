"""Match the preselected rectified PennCOSYVIO images and recover original sensor rows."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from openloris_office import digest,freeze
from penn_camera import Camera,CENTER,GAPS,SEQUENCES,SENSORS,SIZE,WH
from rsvi_romav2 import RoMaV2


def run(a):
    tag=Path(a.sensor)/a.sequence
    src=Path("outputs/penn-frames")/tag
    dest=Path("outputs/penn-matches")/tag
    dest.mkdir(parents=True,exist_ok=True)
    selected=json.loads((src/"selection.json").read_text())
    cam=Camera(a.sensor)
    assert selected["focal"]==cam.focal and selected["gaps"]==list(GAPS)
    assert (selected["sensor"],selected["sequence"])==(a.sensor,a.sequence)
    clip_id=1+SEQUENCES.index(a.sequence)+4*SENSORS.index(a.sensor)
    hub=Path("checkpoints/modern/hub")
    torch.hub.set_dir(str(hub.resolve()))
    torch.set_float32_matmul_precision("highest")
    net=RoMaV2(RoMaV2.Cfg(setting="precise")).eval()
    freeze(dest/"config.json",dict(selection=selected,source=digest(Path(__file__)),gpu=torch.cuda.get_device_name(),
           torch=str(torch.__version__),weights=digest(hub/"checkpoints/romav2.0.1.pt"),matcher=digest(Path(RoMaV2.match.__code__.co_filename)),
           projection=digest(Path(Camera.raw.__code__.co_filename)),preset="precise",budget=5000,nested=500,
           focal=cam.focal,principal=CENTER,clip={"clip":clip_id}))
    @lru_cache(maxsize=8)
    def image(i):
        raw=cv2.imread(str(src/f"{i:06d}.png"))
        assert raw.shape==(SIZE,SIZE,3)
        return cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)
    for j,i in enumerate(selected["anchors"]):
        for gap in GAPS:
            path=dest/f"{i:06d}_{gap:02d}.npz"
            if path.exists():continue
            frames=(i,i+gap)
            imgs=[image(f) for f in frames]
            seed=723000+clip_id*10000+j*40+gap
            torch.manual_seed(seed)
            torch.cuda.synchronize()
            tic=perf_counter()
            result=net.match(*imgs)
            samples,_,_,_=net.sample(result,5000)
            p,q=[v.cpu().numpy()-.5 for v in net.to_pixel_coordinates(samples,SIZE,SIZE,SIZE,SIZE)]
            torch.cuda.synchronize()
            ms=1000*(perf_counter()-tic)
            axes=np.stack([(cam.project(pt)+.5)/WH-.5 for pt in (p,q)],axis=1)
            assert np.isfinite(axes).all()
            idx=np.sort(np.random.default_rng(seed+719).choice(5000,500,replace=False))
            tmp=path.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez_compressed(f,p=p,q=q,rows=axes,idx=idx,ms=ms,frames=frames,seed=seed,clip=clip_id,
                                    stream=a.sensor,stamps=[selected["times"][str(t)] for t in frames])
            tmp.replace(path)
            if a.smoke:
                print("Penn first pair",tag,frames,flush=True)
                return
        if j%24==0:print(tag,j,flush=True)
    assert len(list(dest.glob("??????_??.npz")))==96*3
    (dest/"complete").write_text("288\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("sensor",choices=SENSORS)
    p.add_argument("sequence",choices=SEQUENCES)
    p.add_argument("--smoke",action="store_true")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with torch.inference_mode():run(p.parse_args())
