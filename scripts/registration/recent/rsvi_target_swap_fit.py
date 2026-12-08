"""Estimate pose while changing correspondence targets and holding the sparse start fixed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from rsvi_initialization import physical_rows
from rsvi_solve import CENTER_NS, TumRS, release, setup_view, truth_at, _load_mocap
from rsvi_two_frame import bearings, refine


def solve(job):
    info,k,kd,dist,start,truth,cache,dest,replay=job
    with np.load(cache) as z:
        assert list(z["ids"]) == [f"seq{info['sequence']}_{info[key]}" for key in ("source_ns","target_ns")]
        sparse, dense=z["sparse_original"],z["dense_original"]
        delta=z["sparse_target"]-sparse[:,2:]
        movement=np.linalg.norm(delta*k.diagonal()[:2],axis=1)
        gate=(movement<=5)&(z["sparse_overlap"]>=.5)
        change=delta*gate[:,None]
        variants=[("sparse_original",sparse[:,:2],sparse[:,2:]),("dense_at_sparse",sparse[:,:2],z["sparse_target"]),
                  ("gated",sparse[:,:2],sparse[:,2:]+change),("reversed",sparse[:,:2],sparse[:,2:]-change),
                  ("dense_at_dense",dense[:,:2],z["dense_target"]),("dense_original",dense[:,:2],dense[:,2:])]
        ms=float(z["ms"])
    rows=[]
    for kind,p,q in variants:
        x,y=bearings(p),bearings(q)
        tau=physical_rows(x,y,kd,dist)
        for name,times in [("pose",np.zeros_like(tau)),("physical",tau)]:
            tic=perf_counter()
            model,diagnostic=refine(start,x,y,times,k) if start is not None else (None,{})
            fit_ms=(perf_counter()-tic)*1000
            ok=model is not None and np.isfinite(model).all()
            ang=release.evaluate_R_t(*truth[:2],model[:3],model[3]) if ok and truth is not None else (180.,180.)
            discrepancy=None
            if kind=="sparse_original":
                ref=replay["pose_only" if name=="pose" else name]
                assert ref["valid"]==bool(ok)
                if ok:
                    discrepancy=float(np.max(np.abs(model-np.asarray(ref["model"]))))
                    if discrepancy>1e-7:raise ValueError(("Original sparse replay",discrepancy))
            rows.append(dict(**info,method=kind+"_"+name,valid=bool(ok),truth_available=truth is not None,
                             rotation=ang[0],translation_axis=ang[1],n_acs=len(p),warp_ms=ms,fit_ms=fit_ms,
                             gate_count=int(gate.sum()),sparse_count=len(sparse),median_shift_px=float(np.median(movement)) if len(sparse) else None,
                             model=model.tolist() if ok else None,replay_abs=discrepancy,**diagnostic))
    tmp=dest.with_suffix(".partial")
    tmp.write_text(json.dumps(rows,allow_nan=False)+"\n")
    tmp.replace(dest)


def run(a):
    seq=a.sequence
    cam="cam1"
    root=Path("data/tum-rsvi")
    setup_view(root,a.output/"views"/cam,cam,seq)
    mocap=_load_mocap(str(root/f"dataset-seq{seq}/mav0/mocap0/data.csv"))
    for gap in (10,20):
        tag=f"seq{seq}/{cam}/stride{gap}"
        cache=Path("outputs/rsvi-target-swap")/tag
        dst=a.output/tag
        dst.mkdir(parents=True,exist_ok=True)
        ds=TumRS(str(a.output/"views"/cam),sequences=[seq],strides=[gap],max_pairs=100)
        cfg=json.loads((cache/"config.json").read_text())
        prior=Path("outputs/rsvi-fit-loma")/tag
        assert cfg["sparse"]==json.loads((prior/"config.json").read_text())["extractor"]
        meta=dict(sampling=cfg,refine_sha=sha256(Path(refine.__code__.co_filename).read_bytes()).hexdigest(),
                  source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),workers=a.workers,
                  fit_cpu_host=__import__("socket").gethostname(),scipy=__import__("scipy").__version__)
        path=dst/"config.json"
        if path.exists() and json.loads(path.read_text())!=meta:raise ValueError(path)
        path.write_text(json.dumps(meta,indent=2)+"\n")
        jobs=[]
        for i,ids in enumerate(cfg["sparse"]["pairs"][:1] if a.smoke else cfg["sparse"]["pairs"]):
            out=dst/f"{i:03d}.json"
            if out.exists():continue
            raw=json.loads((Path("outputs/rsvi-loma-solver")/tag/"MSAC"/f"{i:03d}-ac_rs_7direct.json").read_text())
            ts=[int(s.split("_")[1]) for s in ids]
            assert ts==[raw["source_ns"],raw["target_ns"]]
            gt=truth_at(ts,mocap,ds.T_cam_imu,CENTER_NS)
            info=dict(sequence=seq,camera=cam,stride=gap,pair=i,source_ns=ts[0],target_ns=ts[1],sparse_match_ms=raw["match_ms"],
                      sparse_gpu=raw["gpu"],warp_gpu=cfg["gpu"],initial_solver_ms=raw["solver_ms"])
            replay={v["method"]:v for v in json.loads((prior/f"{i:03d}.json").read_text())}
            assert all([v["source_ns"],v["target_ns"]]==ts for v in replay.values())
            model=np.asarray(raw["model"])[:4] if raw["valid"] else None
            jobs.append((info,ds.K_undist,ds.K_dist,ds.dist,model,gt,cache/f"{i:03d}.npz",out,replay))
        with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context("fork")) as pool:
            for n,_ in enumerate(pool.map(solve,jobs),1):
                if n%20==0 or a.smoke: print(tag,n,flush=True)
        if a.smoke:return


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-swap-fit"))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
