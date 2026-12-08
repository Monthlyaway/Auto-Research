"""Run released SupeRANSAC estimators and rescore each saved pose at both reference times."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

from rsvi_roma import TESTS, TumRS, setup_view
import tester_rs_superansac as release
from tum_rs import _load_mocap, _interpolate_mocap

METHODS = ("gs_5pt","ac_rs_7direct","dai_20pt","dai_44pt")
CENTER_NS = 511.5 * 29.4737e3


def truth_at(stamps, mocap, camera_from_body, offset):
    world_from_cam = []
    for t in stamps:
        pos, rot = _interpolate_mocap(t+offset, *mocap)
        if pos is None:
            return None
        pose = np.eye(4)
        pose[:3,:3], pose[:3,3] = rot, pos
        world_from_cam.append(pose @ np.linalg.inv(camera_from_body))
    rel = np.linalg.solve(world_from_cam[1], world_from_cam[0])
    length = np.linalg.norm(rel[:3,3])
    if length < 1e-8:
        return None
    return rel[:3,:3], rel[:3,3]/length, length


def solve(job):
    dst, method, scoring, acs, k, shape, truths, info = job
    settings = SimpleNamespace(sampler="PROSAC",scoring=scoring,lo="NestedRANSAC",fo="LSQ",
                               min_iterations=50,max_iterations=1000)
    h,w = shape
    sizes = [float(w),float(h)]*2
    fy = k[1,1]
    threshold = 1. if method=="gs_5pt" else 2./(fy+k[0,0])
    cfg = release.build_config(settings,threshold)
    err = ""
    try:
        if method == "gs_5pt":
            _, rot, t, ms, ins = release.run_gs_5pt(acs,k,k,sizes,cfg)
            model = None if rot is None else np.vstack((rot,t))
        elif method == "ac_rs_7direct":
            model,ins,ms = release.run_rs_ac_7direct(acs,fy/h,sizes,cfg,0.,"pc")
        else:
            model,ins,ms = release.run_rs_baseline(acs,method,fy/h,sizes,cfg)
    except Exception as exc:
        err = repr(exc)
        model, ins, ms = None, [], 0.
    n = len(ins)
    ok = model is not None and n >= (7 if method=="ac_rs_7direct" else 5)
    if ok:
        model = np.asarray(model)
        ok = np.isfinite(model).all() and np.linalg.norm(model[3])>1e-12
    result = dict(**info, method=method,scoring=scoring,n_inliers=n,solver_ms=ms,
                  valid=bool(ok),error=err,model=model.tolist() if ok else None)
    for label,truth in truths.items():
        if truth is None:
            result[label]=None
            continue
        ang = release.evaluate_R_t(truth[0],truth[1],model[:3],model[3]) if ok else (180.,180.)
        result[label]=dict(rotation=float(ang[0]),translation_axis=float(ang[1]),baseline_m=truth[2])
    tmp = dst.with_suffix(".partial")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(dst)
    return method


def jobs(a):
    view = a.output/"views"/a.camera
    setup_view(a.data,view,a.camera,a.sequence)
    ds = TumRS(str(view),sequences=[a.sequence],strides=[a.stride],max_pairs=100)
    folder = a.cache / f"seq{a.sequence}"/a.camera/f"stride{a.stride}"
    dest = a.output/f"seq{a.sequence}"/a.camera/f"stride{a.stride}"/a.scoring
    dest.mkdir(parents=True,exist_ok=True)
    mocap = _load_mocap(str(a.data/f"dataset-seq{a.sequence}/mav0/mocap0/data.csv"))
    with h5py.File(folder/"acs.h5","r") as f:
        extractor = json.loads(f.attrs["config"])
        if not f.attrs["complete"] or len(ds)!=len(f["acs"]):
            raise ValueError(folder)
        cfg = dict(extractor=extractor,python_source=sha256(Path(__file__).read_bytes()).hexdigest(),
                   binding_sha=sha256(Path(release.pysuperansac.__file__).read_bytes()).hexdigest(),
                   release_driver_sha=sha256(Path(release.__file__).read_bytes()).hexdigest(),
                   threshold_px=1.,sampler="PROSAC",scoring=a.scoring,iterations=[50,1000],
                   lo="NestedRANSAC",fo="LSQ",ac_weight=0.,nonmin_solver="pc",workers=a.workers)
        meta = dest/"config.json"
        if meta.exists() and json.loads(meta.read_text()) != cfg:
            raise ValueError(meta)
        meta.write_text(json.dumps(cfg,indent=2)+"\n")
        todo=[]
        for i,d in enumerate(ds.data):
            entry = f["acs"][str(i)]
            ids = [d["id1"],d["id2"]]
            if ids!=extractor["pairs"][i] or ids!=[entry.attrs["id1"],entry.attrs["id2"]]:
                raise ValueError(ids)
            stamps = [int(x.split("_")[1]) for x in ids]
            raw = truth_at(stamps,mocap,ds.T_cam_imu,0.)
            np.testing.assert_allclose(raw[0],d["R_1_2"],rtol=0,atol=2e-12)
            np.testing.assert_allclose(raw[1],d["T_1_2"],rtol=0,atol=2e-7)
            truths = dict(release_time=raw,physical_time=raw if a.camera=="cam0" else
                          truth_at(stamps,mocap,ds.T_cam_imu,CENTER_NS))
            info = dict(sequence=a.sequence,camera=a.camera,stride=a.stride,pair=i,
                        source_ns=stamps[0],target_ns=stamps[1],match_ms=entry.attrs["ms"],
                        gpu=extractor["gpu"],n_acs=len(entry))
            for method in METHODS:
                dst = dest/f"{i:03d}-{method}.json"
                if not dst.is_file():
                    todo.append((dst,method,a.scoring,entry[:],ds.K_undist,(ds.height,ds.width),truths,info))
            if a.smoke:
                break
        return todo


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--cache",type=Path,default=Path("outputs/rsvi-roma"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-solver"))
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--camera",choices=["cam0","cam1"],required=True)
    p.add_argument("--stride",type=int,choices=[10,20],required=True)
    p.add_argument("--scoring",choices=["MSAC","MAGSAC"],default="MSAC")
    p.add_argument("--smoke",action="store_true")
    a = p.parse_args()
    todo = jobs(a)
    with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context("fork")) as pool:
        for count, method in enumerate(pool.map(solve,todo),1):
            if count%40==0 or a.smoke:
                print(a.sequence,a.camera,a.stride,a.scoring,count,method,flush=True)
