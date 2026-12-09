"""Recover matched precision matrices and local affines on exactly the archived Aria points."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import tarfile
from time import perf_counter

import cv2
import numpy as np
import torch

from hot3d_match import SIZE, maps, sensor
from openloris_office import digest, freeze
from rsvi_affines import MatchedJacobians
from rsvi_romav2 import RoMaV2, get_normalized_grid


def replay(clip, smoke):
    name=clip["sequence"]
    points=Path("outputs/hot3d-matches")/name
    out=Path("outputs/hot3d-precision")/name
    out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((points/"config.json").read_text())
    assert cfg["clip"]==clip and cfg["gpu"]==torch.cuda.get_device_name()
    assert int((points/"complete").read_text())==96
    hub=Path("checkpoints/modern/hub")
    assert digest(hub/"checkpoints/romav2.0.1.pt")==cfg["weights"]
    archive=Path("data/hot3d-clips")/Path(clip["path"]).name
    assert archive.stat().st_size==clip["size"] and digest(archive)==clip["sha256"]
    torch.hub.set_dir(str(hub.resolve()))
    net=RoMaV2(RoMaV2.Cfg(setting="precise")).eval()
    freeze(out/"config.json",dict(matcher=cfg,code=digest(Path(__file__)),
        geometry=digest(Path(sensor.__code__.co_filename)),affines=digest(Path(MatchedJacobians.corrected.__code__.co_filename))))
    with tarfile.open(archive,"r:") as tar:
        @lru_cache(8)
        def frame(i,stream):
            def read(field):
                return tar.extractfile(f"{i:06d}.{field}").read()
            c=json.loads(read("cameras.json"))[stream]["calibration"]
            uv=maps(json.dumps(c,sort_keys=True))
            raw=cv2.imdecode(np.frombuffer(read(f"image_{stream}.jpg"),np.uint8),cv2.IMREAD_COLOR)
            assert raw.shape[:2]==(c["image_height"],c["image_width"])
            img=cv2.cvtColor(cv2.remap(raw,uv,None,cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)
            return img,c,json.loads(read("info.json"))["image_timestamps_ns"][stream]

        for file in sorted(points.glob("*.npz")):
            dst=out/file.name
            if dst.exists():continue
            with np.load(file) as z:
                frames=z["frames"].tolist()
                stream=str(z["stream"])
                images,calib,stamps=zip(*(frame(i,stream) for i in frames),strict=True)
                assert list(stamps)==z["stamps"].tolist()
                torch.manual_seed(int(z["seed"]))
                torch.cuda.synchronize()
                start=perf_counter()
                field=net.match(*images)
                pts,_,pa,pb=net.sample(field,5000)
                pixels=net.to_pixel_coordinates(pts,SIZE,SIZE,SIZE,SIZE)
                idx=z["idx"]
                xy=[]
                for current,key in zip(pixels,("p","q"),strict=True):
                    value=current.cpu().numpy()-.5
                    np.testing.assert_array_equal(value,z[key])
                    xy.append(value[idx].astype(float))
                torch.cuda.synchronize()
                matched=perf_counter()
                ab,ba=field["warp_AB"][0],field["warp_BA"][0]
                grid=get_normalized_grid(1,*ab.shape[:2])[0]
                tr=MatchedJacobians(net)
                tr.warp=torch.cat((torch.cat((grid,ab),-1),torch.cat((ba,grid),-1)),dim=1)
                tr.pts=pts[idx].cpu().numpy()
                _,jac,forward,fallback=tr.corrected(SIZE,SIZE)
                precision=torch.stack((pa[idx],pb[idx]),dim=1).float().cpu().numpy()
                assert np.isfinite(jac).all() and np.linalg.eigvalsh(precision.astype(float)).min()>0
                torch.cuda.synchronize()
                aux_ms=1000*(perf_counter()-matched)
                grads=[]
                for end,(uv,c) in enumerate(zip(xy,calib,strict=True)):
                    wh=np.array([c["image_width"],c["image_height"]])
                    normalized=(sensor(uv,c)+.5)/wh-.5
                    np.testing.assert_allclose(z["rows"][idx,end],normalized,atol=2e-7,rtol=0)
                    grads.append(np.stack([(sensor(uv+d,c)-sensor(uv-d,c))/(.02*wh) for d in .01*np.eye(2)],axis=-1))
                tmp=dst.with_suffix(".partial")
                with tmp.open("wb") as f:
                    np.savez_compressed(f,frames=frames,stamps=stamps,stream=stream,idx=idx,precision=precision,jac=jac,
                        forward=forward,fallback=fallback,grad=np.stack(grads,axis=1),parent_sha=digest(file),
                        match_ms=1000*(matched-start),aux_ms=aux_ms)
                tmp.replace(dst)
                del tr,field,ab,ba
            if smoke:
                print("Exact replay",name,file.name,flush=True)
                return
    assert len(list(out.glob("*.npz")))==96
    (out/"complete").write_text("96\n")
    print(name,96,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("sequence")
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    clip,=[r for r in json.loads(Path("results/hot3d_selection/clips.json").read_text())["clips"] if r["sequence"]==args.sequence]
    torch.set_float32_matmul_precision("highest")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode():replay(clip,args.smoke)
