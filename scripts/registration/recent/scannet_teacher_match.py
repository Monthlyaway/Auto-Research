"""Query the native RoMa v2 forward field at the archived sparse ScanNet source points."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from openloris_office import digest, freeze
from rsvi_romav2 import RoMaV2
from rsvi_target_swap import query
from romav2.geometry import get_normalized_grid, to_normalized, to_pixel


def run(a):
    out=Path("outputs/scannet1500-teacher")
    out.mkdir(exist_ok=True)
    src=Path("outputs/scannet1500-matches/affineloma")
    assert int((src/"complete").read_text())==1500
    cfg=json.loads(Path("outputs/scannet1500-matches/romav2/config.json").read_text())
    assert cfg["setting"]=="scannet1500"
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    torch.set_float32_matmul_precision("highest")
    model=RoMaV2().eval()
    model.apply_setting(cfg["setting"])
    device=next(model.parameters()).device
    assert digest(Path("checkpoints/modern/hub/checkpoints/romav2.0.1.pt"))==cfg["hash"]
    freeze(out/"config.json",dict(dense=cfg,sparse=json.loads((src/"config.json").read_text()),
          gpu=torch.cuda.get_device_name(),source=digest(Path(__file__)),query=digest(Path(query.__code__.co_filename)),
          overlap=.5,radius_pixels=5,fallback=12))
    grid=get_normalized_grid(1,19,23,overload_device=device)
    probe=grid[0,2:-1:4,1:-1:3].reshape(-1,2)+.0017
    torch.testing.assert_close(query(grid,probe),probe,atol=3e-6,rtol=0.)
    with np.load("data/scannet1500/test.npz") as data:keys=data["name"]
    for i in range(a.begin,a.end):
        path=out/f"{i:04d}.npz"
        if path.exists():continue
        file=src/path.name
        key=keys[i]
        with np.load(file) as z:
            np.testing.assert_array_equal(z["key"],key)
            idx=z["idx"]
            p=z["p"][idx]
            (w,h),(wt,ht)=z["size"].tolist()
        scene,sub,first,second=key
        assert sub==0
        folder=Path("data/scannet1500/scans_test")/f"scene0{scene}_00/color"
        torch.cuda.synchronize()
        tic=perf_counter()
        field=model.match(str(folder/f"{first}.jpg"),str(folder/f"{second}.jpg"))
        coords=to_normalized(torch.as_tensor(p,dtype=torch.float32,device=device),H=h,W=w)
        target=to_pixel(query(field["warp_AB"],coords),H=ht,W=wt).cpu().numpy()
        prob=query(field["overlap_AB"],coords)[:,0].cpu().numpy()
        torch.cuda.synchronize()
        ms=1000*(perf_counter()-tic)
        assert target.shape==p.shape and prob.shape==(len(p),) and np.isfinite(target).all() and np.isfinite(prob).all()
        tmp=path.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez_compressed(f,key=key,idx=idx,target=target,overlap=prob,ms=ms,sparse_sha=digest(file))
        tmp.replace(path)
    print("ScanNet teacher",a.begin,a.end,flush=True)
    if len(list(out.glob("????.npz")))==len(keys)==1500:(out/"complete").write_text("1500\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--begin",required=True,type=int)
    p.add_argument("--end",required=True,type=int)
    torch.set_num_threads(2)
    with torch.inference_mode():run(p.parse_args())
