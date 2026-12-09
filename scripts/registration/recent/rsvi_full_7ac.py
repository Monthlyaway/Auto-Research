"""Compare uncapped binding defaults and standalone released 17-parameter BA."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes
from functools import lru_cache
import json
import multiprocessing
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import h5py
import numpy as np

from openloris_office import digest, freeze
from rsvi_solve import CENTER_NS, TumRS, release, setup_view, truth_at, _load_mocap

BUILD=Path("artifacts/rsvi-direct-ba")


@lru_cache(maxsize=1)
def native_ba():
    lib=ctypes.CDLL(str((BUILD/"direct.so").resolve()))
    func=lib.rsvi_direct_ba
    matrix=np.ctypeslib.ndpointer(dtype=np.float64,ndim=2,flags="C_CONTIGUOUS")
    func.argtypes=[matrix,ctypes.c_int,matrix,ctypes.c_double,matrix]
    func.restype=ctypes.c_int
    return func


def settings(k):
    default=release.pysuperansac.RANSACSettings()
    options=SimpleNamespace(min_iterations=default.min_iterations,max_iterations=default.max_iterations,
                            sampler="PROSAC",scoring="MAGSAC",lo="NestedRANSAC",fo="LSQ")
    c=release.build_config(options,2/(k[0,0]+k[1,1]))
    c.local_opt_k=default.local_opt_k
    c.local_optimization_settings.max_iterations=default.local_optimization_settings.max_iterations
    c.final_optimization_settings.max_iterations=default.final_optimization_settings.max_iterations
    actual=[c.min_iterations,c.max_iterations,c.local_opt_k,c.local_optimization_settings.max_iterations,
            c.final_optimization_settings.max_iterations]
    assert actual==[1000,5000,3,20,20]
    return c,actual


def row(name,model,ms,truths):
    valid=model is not None and model.shape==(8,3) and np.isfinite(model).all() and np.linalg.norm(model[3])>1e-12
    r=dict(method=name,valid=bool(valid),ms=ms,model=model.tolist() if valid else None)
    for label,gt in truths.items():
        angles=release.evaluate_R_t(gt[0],gt[1],model[:3],model[3]) if gt is not None and valid else (180.,180.)
        r[label]=dict(rotation=angles[0],translation_axis=angles[1],baseline_m=gt[2]) if gt is not None else None
    return r


def solve(job):
    ac,k,size,info,truths,dst=job
    cfg,_=settings(k)
    dims=np.array(size*2,dtype=np.float64)
    fyh=k[1,1]/size[1]
    tic=perf_counter()
    model,idx,score,iters=release.pysuperansac.estimateRSEssentialMatrix7AC(
        np.ascontiguousarray(ac,dtype=np.float64),fyh,dims,np.ones(len(ac)),
        config=cfg,ac_weight=1.,nonmin_solver="ba")
    elapsed=1000*(perf_counter()-tic)
    idx=np.asarray(idx,dtype=int)
    assert len(np.unique(idx))==len(idx) and np.all((idx>=0)&(idx<len(ac)))
    m=np.ascontiguousarray(model,dtype=np.float64) if model is not None and len(idx)>=7 else None
    full=row("binding_defaults",m,elapsed,truths)
    tic=perf_counter()
    opt=None
    status=0
    if full["valid"]:
        out=np.empty((8,3))
        status=native_ba()(np.ascontiguousarray(ac[idx],dtype=np.float64),len(idx),m,fyh,out)
        if status==1: opt=out
        assert status>=0
    extra=row("direct_affine_lm",opt,1000*(perf_counter()-tic),truths)
    payload=dict(**info,rows=[full,extra],inliers=idx.tolist(),iterations=int(iters),score=float(score) if np.isfinite(score) else None,
                 direct_ba_status=status)
    tmp=dst.with_suffix(".partial")
    tmp.write_text(json.dumps(payload,allow_nan=False)+"\n")
    tmp.replace(dst)


def run(a):
    seq=a.sequence
    view=a.output/"views/cam1"
    setup_view(a.data,view,"cam1",seq)
    mocap=_load_mocap(str(a.data/f"dataset-seq{seq}/mav0/mocap0/data.csv"))
    native_ba()
    for gap in (10,20):
        tag=f"seq{seq}/cam1/stride{gap}"
        folder=a.output/tag
        folder.mkdir(parents=True,exist_ok=True)
        ds=TumRS(str(view),sequences=[seq],strides=[gap],max_pairs=100)
        with h5py.File(a.cache/tag/"acs.h5") as cache:
            parent=json.loads(cache.attrs["config"])
            original=json.loads((Path("outputs/rsvi-roma-affine-lm")/tag/"MAGSAC/config.json").read_text())
            assert cache.attrs["complete"] and parent==original["extractor"]
            freeze(folder/"config.json",dict(parent=original,code_sha=digest(Path(__file__)),settings=settings(ds.K_undist)[1],
                shared_object=digest(Path(release.pysuperansac.__file__)),ba_manifest=(BUILD/"manifest.sha256").read_text(),
                build=(BUILD/"compiler.txt").read_text(),workers=a.workers,k=ds.K_undist.tolist(),size=[ds.width,ds.height]))
            jobs=[]
            for i,ids in enumerate(parent["pairs"][:1] if a.smoke else parent["pairs"]):
                dest=folder/f"{i:03d}.json"
                if dest.exists():continue
                entry=cache["acs"][str(i)]
                assert ids==[entry.attrs["id1"],entry.attrs["id2"]]
                ts=[int(v.split("_")[1]) for v in ids]
                truths={name:truth_at(ts,mocap,ds.T_cam_imu,offset) for name,offset in (("nominal",0.),("center",CENTER_NS))}
                info=dict(sequence=seq,camera="cam1",stride=gap,pair=i,source_ns=ts[0],target_ns=ts[1],match_gpu=parent["gpu"],match_ms=entry.attrs["ms"])
                jobs.append((entry[:],ds.K_undist,[ds.width,ds.height],info,truths,dest))
        with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context("fork")) as pool:
            for i,_ in enumerate(pool.map(solve,jobs),1):
                if i%20==0 or a.smoke: print(tag,i,flush=True)
        if a.smoke:return
        assert len(list(folder.glob("???.json")))==100
        (folder/"complete").write_text("100\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--cache",type=Path,default=Path("outputs/rsvi-roma"))
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-full-7ac"))
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--smoke",action="store_true")
    run(p.parse_args())
