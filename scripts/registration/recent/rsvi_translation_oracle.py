"""Measure the pose value of true within-readout camera-center displacements."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import cv2
import h5py
import numpy as np
from scipy.optimize import least_squares

from rsvi_angular_modes import pose_at, residual
from rsvi_initialization import physical_rows
from rsvi_solve import CENTER_NS, TumRS, release, setup_view, truth_at, _load_mocap
from rsvi_two_frame import RATE_SCALE, SCALES, bearings, refine, robust_residual, tangent_basis
from tum_rs import _interpolate_mocap


def shutter_displacements(timestamps,mocap,cam_from_body,baseline):
    body_from_cam=np.linalg.inv(cam_from_body)
    velocities=[]
    for ts in timestamps:
        centers=[]
        rotations=[]
        for dt in (0.,CENTER_NS,2*CENTER_NS):
            pos,r=_interpolate_mocap(ts+dt,*mocap)
            if pos is None:return None
            centers.append(pos+r@body_from_cam[:3,3])
            rotations.append(r@body_from_cam[:3,:3])
        velocities.append(rotations[1].T@(centers[2]-centers[0])*(1024/1023)/baseline)
    return np.array(velocities)


def lines(r,t,w,v,tau,travel,kind,x,y,focal):
    if kind=="zero":return residual(r,t,w,x,y,tau,focal)
    increments=travel[:,:1]*(r@v[0])-travel[:,1:]*v[1]
    if kind=="parallel":
        increments=(increments@t)[:,None]*t
    return residual(r,t+increments,w,x,y,tau,focal)


def fit_one(start,x,y,tau,travel,k,velocity,kind,sign):
    r0=start[:3]
    t0=sign*start[3]/np.linalg.norm(start[3])
    basis=tangent_basis(t0)
    focal=k.diagonal()[:2]
    def unpack(p):
        return (*pose_at(p,r0,t0,basis),p[5:].reshape(2,3))
    def fun(p,scale):
        r,t,w=unpack(p)
        pixels=lines(r,t,w,velocity,tau,travel,kind,x,y,focal)
        return np.r_[robust_residual(pixels,scale),p[5:]/RATE_SCALE]
    p=np.zeros(11)
    bounds=np.r_[np.full(5,-np.inf),np.full(6,-.3)]
    for scale in SCALES:
        opt=least_squares(fun,p,args=(scale,),bounds=(bounds,-bounds),max_nfev=30,xtol=1e-6,ftol=1e-6,gtol=1e-6)
        p=opt.x
    r,t,w=unpack(p)
    return float(opt.fun@opt.fun),np.vstack((r,t)),w,int(opt.status)


def evaluate(job):
    info, ac, intrinsics, velocity, gt, ref, start, dest = job
    k,kd,dist=intrinsics
    x,y=bearings(ac[:,:2]),bearings(ac[:,2:4])
    tau=physical_rows(x,y,kd,dist)
    rng=np.random.default_rng(811+info["pair"])
    mixed=np.column_stack([tau[rng.permutation(len(x)),j] for j in (0,1)])
    diag=dict(oracle_available=velocity is not None,truth_available=gt is not None)
    gyro=ref["gyro_rates"].get("omega")
    if velocity is not None:
        diag.update(velocity=velocity.tolist(),baseline_m=gt[2])
        transverse=np.stack((gt[0]@velocity[0],velocity[1]))
        transverse-=((transverse@gt[1])[:,None])*gt[1]
        diag["transverse_norm"]=np.linalg.norm(transverse,axis=1).tolist()
        if gyro is not None and len(x):
            for label in ("zero","known","parallel"):
                px=lines(gt[0],gt[1],np.array(gyro),velocity,tau,tau,label,x,y,k.diagonal()[:2])
                diag[label+"_gt_sampson_px"]=float(np.median(np.abs(px)))
    rows=[]
    for kind,travel in (("zero",tau),("known",tau),("parallel",tau),("shuffled",mixed)):
        tic=perf_counter()
        valid=False
        kwargs={}
        if start is not None and velocity is not None:
            costs=[]
            hypotheses=[]
            for sign in (1,-1):
                fit=fit_one(start,x,y,tau,travel,k,velocity,kind,sign)
                hypotheses.append(fit)
                costs.append(fit[0])
            selected=int(np.argmin(costs))
            _,model,w,status=hypotheses[selected]
            valid=bool(np.isfinite(model).all())
            kwargs=dict(sign=(1,-1)[selected],objectives=costs,omega=w.tolist(),status=status,model=model.tolist())
            if kind=="zero":
                # The antisymmetric branch may tie, compare the original sign
                # against the identical six-parameter forward objective.
                direct=hypotheses[0][1]
                archived=np.asarray(ref["physical"]["model"])
                diag["zero_model_replay_max"]=float(np.max(np.abs(direct-archived)))
                diag["zero_objective_replay_abs"]=abs(costs[0]-ref["physical"]["final"])
        ms=(perf_counter()-tic)*1000
        ang=release.evaluate_R_t(gt[0],gt[1],model[:3],model[3]) if valid and gt is not None else (180.,180.)
        rows.append(dict(**info,kind=kind,valid=valid,rotation=ang[0],translation_axis=ang[1],ms=ms,**kwargs))
    tmp=dest.with_suffix(".partial")
    tmp.write_text(json.dumps(dict(fits=rows,diagnostic=diag),allow_nan=False)+"\n")
    tmp.replace(dest)


def run(a):
    seq=a.sequence
    root=Path("data/tum-rsvi")
    cam="cam1"
    view=a.output/"views"/cam
    setup_view(root,view,cam,seq)
    mocap=_load_mocap(str(root/f"dataset-seq{seq}/mav0/mocap0/data.csv"))
    for gap in (10,20):
        ds=TumRS(str(view),sequences=[seq],strides=[gap],max_pairs=100)
        tag=f"seq{seq}/{cam}/stride{gap}"
        folder=a.output/tag
        folder.mkdir(exist_ok=True,parents=True)
        frozen=json.loads((a.full/tag/"config.json").read_text())
        with h5py.File(a.cache/tag/"acs.h5") as h:
            cfg=json.loads(h.attrs["config"])
            assert h.attrs["complete"] and frozen["extractor"]==cfg
            metadata=dict(fit=frozen,source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
                          signed_residual_sha=sha256(Path(residual.__code__.co_filename).read_bytes()).hexdigest(),
                          source_pose=sha256((root/f"dataset-seq{seq}/mav0/mocap0/data.csv").read_bytes()).hexdigest(),
                          workers=a.workers,prior=RATE_SCALE,scales=SCALES)
            path=folder/"config.json"
            if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(metadata)): raise ValueError(path)
            path.write_text(json.dumps(metadata,indent=2)+"\n")
            jobs=[]
            for i,ids in enumerate(cfg["pairs"][:1] if a.smoke else cfg["pairs"]):
                out=folder/f"{i:03d}.json"
                if out.exists():continue
                entry=h["acs"][str(i)]
                ts=[int(val.split("_")[1]) for val in ids]
                src=json.loads((a.solvers/tag/"MSAC"/f"{i:03d}-ac_rs_7direct.json").read_text())
                assert ids==[entry.attrs["id1"],entry.attrs["id2"]] and ts==[src["source_ns"],src["target_ns"]]
                gt=truth_at(ts,mocap,ds.T_cam_imu,CENTER_NS)
                v=shutter_displacements(ts,mocap,ds.T_cam_imu,gt[2]) if gt is not None else None
                start=np.asarray(src["model"])[:4] if src["valid"] else None
                records=json.loads((a.full/tag/f"{i:03d}.json").read_text())
                assert all(ts==[r["source_ns"],r["target_ns"]] for r in records)
                info=dict(sequence=seq,camera=cam,stride=gap,pair=i,source_ns=ts[0],target_ns=ts[1],n_acs=len(entry))
                jobs.append((info,entry[:],(ds.K_undist,ds.K_dist,ds.dist),v,gt,{r["method"]:r for r in records},start,out))
        with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context("fork")) as pool:
            for n,_ in enumerate(pool.map(evaluate,jobs),1):
                if n%25==0 or a.smoke:print(tag,n,flush=True)
        if a.smoke:return


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--full",type=Path,required=True)
    p.add_argument("--solvers",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--workers",type=int,default=4)
    cv2.setNumThreads(1)
    run(p.parse_args())
