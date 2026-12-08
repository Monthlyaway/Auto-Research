"""Separate fixed-source selection from local and dense target localization."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from rsvi_initialization import patch_update, physical_rows
from rsvi_solve import CENTER_NS,TumRS,release,setup_view,truth_at,_load_mocap
from rsvi_two_frame import bearings,refine

_MAPS=None


def solve(job):
    info,intrinsics,paths,cache,start,gt,dest=job
    k,kd,dist=intrinsics
    focal=k.diagonal()[:2]
    with np.load(cache) as z:
        assert list(z["ids"])==[f"seq{info['sequence']}_{info[label]}" for label in ("source_ns","target_ns")]
        ac=z["sparse_original"]
        orig=ac[:,2:]
        dense=z["sparse_target"]
        within=np.linalg.norm((dense-orig)*focal,axis=1)<=5
        gate=within & (z["sparse_overlap"]>=.5)
        warp_ms=float(z["ms"])
    rng=np.random.default_rng(1709+info["pair"])
    same_size=np.sort(rng.choice(len(orig),size=int(gate.sum()),replace=False))
    tick=perf_counter()
    images=[cv2.remap(cv2.imread(path,cv2.IMREAD_GRAYSCALE),*_MAPS,interpolation=cv2.INTER_LINEAR) for path in paths]
    delta,keep=patch_update(images,ac[:,:2]*focal+k[:2,2],orig*focal+k[:2,2])
    patch_ms=1000*(perf_counter()-tick)
    local_fallback=keep.sum()<12
    lk_ids=np.arange(len(orig)) if local_fallback else np.flatnonzero(keep)
    updates=orig if local_fallback else orig+delta/focal
    methods=[("gate_sparse",np.flatnonzero(gate),orig,warp_ms),("gate_dense",np.flatnonzero(gate),dense,warp_ms),
             ("random_sparse",same_size,orig,warp_ms),("random_dense",same_size,dense,warp_ms),
             ("lk_sparse",lk_ids,orig,patch_ms),("lk_updated",lk_ids,updates,patch_ms)]
    rows=[]
    for name,ids,target,extra in methods:
        x,y=bearings(ac[ids,:2]),bearings(target[ids])
        tau=physical_rows(x,y,kd,dist)
        tic=perf_counter()
        res,diagnostics=refine(start,x,y,tau,k) if start is not None and len(ids)>=7 else (None,{})
        ms=1000*(perf_counter()-tic)
        ok=res is not None and np.isfinite(res).all()
        angle=release.evaluate_R_t(gt[0],gt[1],res[:3],res[3]) if ok and gt is not None else (180.,180.)
        rows.append(dict(**info,method=name,truth_available=gt is not None,rotation=angle[0],translation_axis=angle[1],
            model=res.tolist() if ok else None,ms=ms,valid=bool(ok),n_acs=len(ids),original_n=len(orig),gate_n=int(gate.sum()),
            lk_n=int(keep.sum()),lk_fallback=bool(local_fallback),prepare_ms=extra,**diagnostics))
    tmp=dest.with_suffix(".partial")
    tmp.write_text(json.dumps(rows,allow_nan=False)+"\n")
    tmp.replace(dest)


def run(a):
    global _MAPS
    seq=a.sequence
    root=Path("data/tum-rsvi")
    view=a.output/"views/cam1"
    setup_view(root,view,"cam1",seq)
    mocap=_load_mocap(str(root/f"dataset-seq{seq}/mav0/mocap0/data.csv"))
    for gap in (10,20):
        tag=f"seq{seq}/cam1/stride{gap}"
        ds=TumRS(str(view),sequences=[seq],strides=[gap],max_pairs=100)
        _MAPS=(ds._map1,ds._map2)
        cache=Path("outputs/rsvi-target-swap")/tag
        cfg=json.loads((cache/"config.json").read_text())
        folder=a.output/tag
        folder.mkdir(parents=True,exist_ok=True)
        meta=dict(extractor=cfg["sparse"],swap=cfg,workers=a.workers,source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
                  patch_sha=sha256(Path(patch_update.__code__.co_filename).read_bytes()).hexdigest(),
                  refine_sha=sha256(Path(refine.__code__.co_filename).read_bytes()).hexdigest())
        path=folder/"config.json"
        if path.exists() and json.loads(path.read_text())!=meta:raise ValueError(path)
        path.write_text(json.dumps(meta,indent=2)+"\n")
        jobs=[]
        for i,ids in enumerate(cfg["sparse"]["pairs"][:1] if a.smoke else cfg["sparse"]["pairs"]):
            dst=folder/f"{i:03d}.json"
            if dst.exists():continue
            raw=json.loads((Path("outputs/rsvi-loma-solver")/tag/"MSAC"/f"{i:03d}-ac_rs_7direct.json").read_text())
            ts=[int(v.split("_")[1]) for v in ids]
            assert ids==[ds.data[i]["id1"],ds.data[i]["id2"]] and ts==[raw["source_ns"],raw["target_ns"]]
            paths=[str(ds.data[i][key]) for key in ("img_path1","img_path2")]
            info=dict(sequence=seq,camera="cam1",stride=gap,pair=i,source_ns=ts[0],target_ns=ts[1],match_ms=raw["match_ms"],
                      match_gpu=raw["gpu"],warp_gpu=cfg["gpu"],initial_solver_ms=raw["solver_ms"])
            gt=truth_at(ts,mocap,ds.T_cam_imu,CENTER_NS)
            start=np.asarray(raw["model"])[:4] if raw["valid"] else None
            jobs.append((info,(ds.K_undist,ds.K_dist,ds.dist),paths,cache/f"{i:03d}.npz",start,gt,dst))
        with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context("fork")) as pool:
            for n,_ in enumerate(pool.map(solve,jobs),1):
                if n%25==0 or a.smoke:print(tag,n,flush=True)
        if a.smoke:return


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",required=True,type=int)
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-target-subset"))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
