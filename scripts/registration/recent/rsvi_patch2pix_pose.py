"""Measure two-endpoint Patch2Pix refinement at fixed sparse pose initialization."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from openloris_office import digest, freeze
from rsvi_initialization import physical_rows
from rsvi_solve import CENTER_NS, TumRS, release, setup_view, truth_at, _load_mocap
from rsvi_two_frame import bearings, refine


def solve(job):
    ac,path,k,kd,dist,init,ids,gt,info,dest=job
    f=k.diagonal()[:2]
    with np.load(path) as p:
        assert list(p["ids"])==ids
        xy=np.concatenate([ac[:,j:j+2]*f+k[:2,2] for j in (0,2)],axis=1)
        np.testing.assert_array_equal(xy.astype(np.float32),p["original"])
        fine=p["refined"].astype(float)
        keep=p["probability"]>.5
        front_ms=float(p["ms"])
    fallback=keep.sum()<12
    # The archived map is expressed in normalized bearings. Convert its two
    # coordinate axes to pixels before transporting the moving source point.
    jac=ac[:,[6,9,7,10]].reshape(-1,2,2)*f[None,:,None]/f[None,None,:]
    shift=fine-xy
    transported=np.column_stack((xy[:,:2],fine[:,2:]-np.einsum("nij,nj->ni",jac,shift[:,:2])))
    use=np.ones(len(ac),bool)
    rows=[]
    for name,coordinates,mask in (("p2p_joint",fine,use),("p2p_confident",xy if fallback else fine,use if fallback else keep),
                                ("p2p_transport",transported,use)):
        p,q=[bearings((coordinates[mask,j:j+2]-k[:2,2])/f) for j in (0,2)]
        tic=perf_counter()
        tau=physical_rows(p,q,kd,dist)
        m,stats=refine(init,p,q,tau,k) if init is not None and len(p)>=7 else (None,{})
        elapsed=1000*(perf_counter()-tic)
        valid=m is not None and np.isfinite(m).all()
        angle=release.evaluate_R_t(gt[0],gt[1],m[:3],m[3]) if valid and gt is not None else (180.,180.)
        rows.append(dict(**info,method=name,truth_available=gt is not None,valid=bool(valid),model=m.tolist() if valid else None,
                    rotation=angle[0],translation_axis=angle[1],fit_ms=elapsed,feature_ms=front_ms,
                    n_acs=int(mask.sum()),original=len(ac),accepted=int(keep.sum()),fallback=bool(name=="p2p_confident" and fallback),
                    source_movement=float(np.median(np.linalg.norm(shift[:,:2],axis=1))) if len(ac) else None,
                    target_movement=float(np.median(np.linalg.norm(shift[:,2:],axis=1))) if len(ac) else None,**stats))
    tmp=dest.with_suffix(".partial")
    tmp.write_text(json.dumps(rows,allow_nan=False)+"\n")
    tmp.replace(dest)


def run(a):
    seq=a.sequence
    view=a.output/"views/cam1"
    setup_view(a.data,view,"cam1",seq)
    mocap=_load_mocap(str(a.data/f"dataset-seq{seq}/mav0/mocap0/data.csv"))
    for gap in (10,20):
        ds=TumRS(str(view),sequences=[seq],strides=[gap],max_pairs=100)
        tag=f"seq{seq}/cam1/stride{gap}"
        p=a.input/tag
        folder=a.output/tag
        folder.mkdir(parents=True,exist_ok=True)
        cfg=json.loads((p/"config.json").read_text())
        assert (p/"complete").read_text().strip()=="100"
        freeze(folder/"config.json",dict(matcher=cfg,source=digest(Path(__file__)),fit_sha=digest(Path(refine.__code__.co_filename)),
                                        workers=a.workers))
        np.testing.assert_array_equal(cfg["k"],ds.K_undist)
        jobs=[]
        with h5py.File(Path("outputs/rsvi-loma")/tag/"acs.h5") as h:
            assert cfg["extractor"]==json.loads(h.attrs["config"]) and h.attrs["complete"]
            for i,ids in enumerate(cfg["extractor"]["pairs"][:1] if a.smoke else cfg["extractor"]["pairs"]):
                dst=folder/f"{i:03d}.json"
                if dst.exists():continue
                base=json.loads((Path("outputs/rsvi-loma-solver")/tag/"MSAC"/f"{i:03d}-ac_rs_7direct.json").read_text())
                ts=[int(v.split("_")[1]) for v in ids]
                e=h["acs"][str(i)]
                assert ts==[base["source_ns"],base["target_ns"]] and ids==[e.attrs["id1"],e.attrs["id2"]]
                gt=truth_at(ts,mocap,ds.T_cam_imu,CENTER_NS)
                start=np.asarray(base["model"])[:4] if base["valid"] else None
                info=dict(sequence=seq,camera="cam1",stride=gap,pair=i,source_ns=ts[0],target_ns=ts[1],
                    match_gpu=base["gpu"],refiner_gpu=cfg["gpu"],match_ms=base["match_ms"],initial_solver_ms=base["solver_ms"])
                jobs.append((e[:],p/f"{i:03d}.npz",ds.K_undist,ds.K_dist,ds.dist,start,ids,gt,info,dst))
        with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context("fork")) as pool:
            for i,_ in enumerate(pool.map(solve,jobs),1):
                if i%25==0 or a.smoke:print(tag,i,flush=True)
        if a.smoke:return
        assert len(list(folder.glob("???.json")))==100
        (folder/"complete").write_text("100\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--input",type=Path,default=Path("outputs/rsvi-patch2pix"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-patch2pix-pose"))
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--workers",type=int,default=4)
    run(p.parse_args())
