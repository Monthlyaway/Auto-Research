"""Repeat the complete raw comparator on the hardware that produces the restored observations."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import h5py
import numpy as np
import torch

from openloris_office import digest,freeze
from rsvi_roma import TumRS,setup_view
from rsvi_romav2 import RoMaV2
from rsvi_solve import CENTER_NS,_load_mocap,release,truth_at
from rsvi_temporal_precision import initial,observe,refine_mode,score


def run(a):
    dsroot=Path("data/tum-rsvi")
    seq=a.sequence
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    net=RoMaV2(RoMaV2.Cfg(setting="precise")).eval()
    view=out/"views/cam1"
    setup_view(dsroot,view,"cam1",seq)
    mocap=_load_mocap(str(dsroot/f"dataset-seq{seq}/mav0/mocap0/data.csv"))
    freeze(out/"config.json",dict(compute=digest(Path(__file__)),comparison=digest(Path(observe.__code__.co_filename)),
            weights=digest(Path("checkpoints/modern/hub/checkpoints/romav2.0.1.pt")),solver=digest(Path(release.pysuperansac.__file__)),
            gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),opencv=cv2.__version__))
    for gap in (10,20):
        tag=f"seq{seq}/cam1/stride{gap}"
        cell=out/tag
        cell.mkdir(parents=True,exist_ok=True)
        ds=TumRS(str(view),sequences=[seq],strides=[gap],max_pairs=100)
        k=ds.K_undist
        size=(ds.width,ds.height)
        with h5py.File(Path("outputs/rsvi-romav2")/tag/"acs.h5") as raw:
            config=json.loads(raw.attrs["config"])
            freeze(cell/"source.json",config)
            for i,pair in enumerate(ds.data):
                dst=cell/f"{i:03d}.json"
                if dst.exists():continue
                old=raw["acs"][str(i)]
                ids=[pair["id1"],pair["id2"]]
                assert ids==config["pairs"][i]==[old.attrs[k] for k in ("id1","id2")]
                seed=912+10000*seq+100*gap+i
                assert seed==old.attrs["seed"]
                torch.cuda.synchronize()
                start=perf_counter()
                images=[ds._load_and_undistort(pair["img_path"+str(j)]) for j in (1,2)]
                loaded=perf_counter()
                ac,prec=observe(net,images,ds,seed)
                torch.cuda.synchronize()
                match_ms=1000*(perf_counter()-loaded)
                orig=old[:]
                diag=raw["diagnostics"][str(i)]
                old_prec=np.stack([diag[key][:] for key in ("precision_a","precision_b")],axis=1)
                past_gpu=config["gpu"]
                gt=truth_at([int(v.split("_")[1]) for v in ids],mocap,ds.T_cam_imu,CENTER_NS)
                assert gt is not None
                rows=[]
                for init in ("7ac","5pt"):
                    tic=perf_counter()
                    m=initial(ac,k,size,init,seed)
                    initial_ms=1000*(perf_counter()-tic)
                    for mode in (("central_cov","angular_cov") if init=="7ac" else ("angular_cov",)):
                        tic=perf_counter()
                        pose=refine_mode(m,ac,prec,k,ds.K_dist,ds.dist,size,mode)
                        rows.append(score("raw_"+init+"_"+mode,pose,gt,initial_ms=initial_ms,fit_ms=1000*(perf_counter()-tic),
                                          match_ms=match_ms,decode_restore_ms=1000*(loaded-start)))
                path=dst.with_suffix(".npz")
                tmp=path.with_suffix(".partial")
                with tmp.open("wb") as f:np.savez_compressed(f,ids=ids,ac=ac,precision=prec)
                tmp.replace(path)
                tmp=dst.with_suffix(".partial")
                tmp.write_text(json.dumps(dict(seq=seq,gap=gap,i=i,ids=ids,rows=rows,original_gpu=past_gpu,
                    exact_coordinates=bool(np.array_equal(orig[:,:4],ac[:,:4])),exact_affines=bool(np.array_equal(orig[:,6:],ac[:,6:])),
                    exact_precision=bool(np.array_equal(old_prec,prec))),allow_nan=False)+"\n")
                tmp.replace(dst)
                if a.smoke:
                    print("Raw replay",tag,i,flush=True)
                    return
            assert len(list(cell.glob("???.json")))==len(ds)==100
            (cell/"complete").write_text("100\n")
            print(tag,100,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-temporal-raw"))
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():run(p.parse_args())
