"""Run the release's affine LM path and score at both camera reference times."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

from rsvi_solve import CENTER_NS, release, truth_at, _load_mocap
from rsvi_roma import TumRS, setup_view


def solve(job):
    acs, k, dims, truths, info, dst = job
    options = SimpleNamespace(sampler="PROSAC",scoring=info["scoring"],lo="NestedRANSAC",fo="LSQ",
                              min_iterations=50,max_iterations=1000)
    cfg = release.build_config(options,2/(k[0,0]+k[1,1]))
    model, ins, ms = release.run_rs_ac_7direct(acs,k[1,1]/dims[1],dims*2,cfg,1.,"ba")
    ok = model is not None and len(ins)>=7 and np.isfinite(model).all() and np.linalg.norm(model[3])>1e-12
    row = dict(**info,valid=bool(ok),model=model.tolist() if ok else None,solver_ms=ms,n_inliers=len(ins))
    for ref, gt in truths.items():
        if gt is None:
            row[ref]=None
        else:
            ang=release.evaluate_R_t(gt[0],gt[1],model[:3],model[3]) if ok else (180.,180.)
            row[ref]=dict(rotation=ang[0], translation_axis=ang[1], baseline_m=gt[2])
    tmp=dst.with_suffix(".partial")
    tmp.write_text(json.dumps(row,allow_nan=False)+"\n")
    tmp.replace(dst)


def run(a):
    tag=f"seq{a.sequence}/{a.camera}/stride{a.stride}"
    view=a.output/"views"/a.camera
    archive=setup_view(a.data,view,a.camera,a.sequence)
    ds=TumRS(str(view),sequences=[a.sequence],strides=[a.stride],max_pairs=100)
    folder=a.output/tag/a.scoring
    folder.mkdir(exist_ok=True,parents=True)
    mocap=_load_mocap(str(a.data/f"dataset-seq{a.sequence}/mav0/mocap0/data.csv"))
    with h5py.File(a.cache/tag/"acs.h5","r") as cache:
        extractor=json.loads(cache.attrs["config"])
        assert cache.attrs["complete"] and extractor["archive"]==archive["sha256"] and len(cache["acs"])==100
        cfg=dict(extractor=extractor,source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
                 binding=sha256(Path(release.pysuperansac.__file__).read_bytes()).hexdigest(),
                 sampler="PROSAC",threshold_px=1,scoring=a.scoring,nonmin_solver="ba",ac_weight=1,
                 iterations=[50,1000],workers=a.workers,lo="NestedRANSAC",fo="LSQ")
        meta=folder/"config.json"
        if meta.exists() and json.loads(meta.read_text())!=cfg:
            raise ValueError(meta)
        meta.write_text(json.dumps(cfg,indent=2)+"\n")
        jobs=[]
        for i,ids in enumerate(extractor["pairs"]):
            dst=folder/f"{i:03d}-ac_rs_7direct.json"
            entry=cache["acs"][str(i)]
            assert ids==[entry.attrs["id1"],entry.attrs["id2"]]
            if dst.exists():
                continue
            stamps=[int(v.split("_")[1]) for v in ids]
            raw=truth_at(stamps,mocap,ds.T_cam_imu,0.)
            refs=dict(release_time=raw,physical_time=raw if a.camera=="cam0" else truth_at(stamps,mocap,ds.T_cam_imu,CENTER_NS))
            info=dict(sequence=a.sequence,camera=a.camera,stride=a.stride,pair=i,source_ns=stamps[0],target_ns=stamps[1],
                      method="ac_rs_7direct",scoring=a.scoring,ac_weight=1,nonmin_solver="ba",
                      n_acs=len(entry),match_ms=entry.attrs["ms"],gpu=extractor["gpu"])
            jobs.append((entry[:],ds.K_undist,[ds.width,ds.height],refs,info,dst))
            if a.smoke:
                break
    with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context("fork")) as pool:
        for i,_ in enumerate(pool.map(solve,jobs),1):
            if i%25==0 or a.smoke:
                print(tag,a.scoring,i,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--camera",choices=["cam0","cam1"],required=True)
    p.add_argument("--stride",type=int,choices=[10,20],required=True)
    p.add_argument("--scoring",choices=["MSAC","MAGSAC"],default="MAGSAC")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--smoke",action="store_true")
    run(p.parse_args())
