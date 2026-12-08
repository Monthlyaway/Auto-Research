"""Test identifiable angular modes of an isolated two-view rolling-shutter pair."""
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
from scipy.spatial.transform import Rotation

from rsvi_two_frame import RATE_SCALE, SCALES, bearings, robust_residual, tangent_basis
from rsvi_solve import CENTER_NS, TumRS, release, setup_view, truth_at, _load_mocap


def modes(w,r):
    first=r@w[0]
    return .5*(w[1]+first), .5*(w[1]-first)


def residual(r,t,w,x,y,tau,focal):
    a=Rotation.from_rotvec(-tau[:,0,None]*w[0])
    b=Rotation.from_rotvec(-tau[:,1,None]*w[1])
    ux=a.apply(x)
    uy=b.apply(y)
    line_y=np.cross(t,ux@r.T)
    line_x=np.cross(uy,t)@r
    signed=np.einsum("ij,ij->i",uy,line_y)
    ly=b.apply(line_y,inverse=True)
    lx=a.apply(line_x,inverse=True)
    norm=np.sqrt(np.sum((lx[:,:2]/focal)**2+(ly[:,:2]/focal)**2,axis=1))
    return (signed/np.maximum(norm,1e-12))[:,None]


def pose_at(v,r0,t0,basis):
    r=Rotation.from_rotvec(v[:3]).as_matrix()@r0
    t=t0+basis@v[3:5]
    return r,t/np.linalg.norm(t)


def evaluate_mode(which,pose,x,y,tau,focal):
    r0,t0=pose[:3],pose[3]/np.linalg.norm(pose[3])
    basis=tangent_basis(t0)
    free=6 if which=="shrink_common" else 3
    p=np.zeros(5+free)
    lo=np.r_[np.full(5,-np.inf),np.full(free,-.3)]
    def unpack(v):
        r,t=pose_at(v,r0,t0,basis)
        part=v[5:]
        if which=="shrink_common":
            w=part.reshape(2,3)
        else:
            sign=-1 if which=="differential" else 1
            w=np.stack([sign*r.T@part,part])
        return r,t,w
    def fun(v,scale):
        r,t,w=unpack(v)
        vals=robust_residual(residual(r,t,w,x,y,tau,focal),scale)
        penalties=w.ravel()/RATE_SCALE
        if which=="shrink_common":
            penalties=np.r_[penalties,modes(w,r)[0]/.01]
        return np.r_[vals,penalties]
    for scale in SCALES:
        ans=least_squares(fun,p,args=(scale,),bounds=(lo,-lo),max_nfev=30,
                          xtol=1e-6,ftol=1e-6,gtol=1e-6)
        p=ans.x
    return (*unpack(p),int(ans.status))


def spectrum(model,w,x,y,tau,focal):
    """Local point-residual geometry after projecting out the pose tangent space."""
    r0,t0=model[:3],model[3]/np.linalg.norm(model[3])
    c,d=modes(w,r0)
    basis=tangent_basis(t0)
    def fun(v):
        r,t=pose_at(v,r0,t0,basis)
        cm,dm=c+v[5:8],d+v[8:11]
        wnew=np.stack([r.T@(cm-dm),cm+dm])
        return residual(r,t,wnew,x,y,tau,focal).ravel()
    step=np.eye(11)*1e-6
    jac=np.column_stack([(fun(dx)-fun(-dx))/(2e-6) for dx in step])
    # Cauchy IRLS weights at the frozen physical solution; no prior rows.
    jac/=np.sqrt(1+fun(np.zeros(11))**2)[:,None]
    pose=jac[:,:5]
    angular=jac[:,5:]-pose@np.linalg.lstsq(pose,jac[:,5:],rcond=1e-10)[0]
    return {key:np.linalg.svd(mat,compute_uv=False).tolist() for key,mat in
            [("common_sv",angular[:,:3]),("difference_sv",angular[:,3:]),("joint_sv",angular)]}


def fit(job):
    info,start,full,gyro,x,y,tau,focal,gt,dest=job
    values=[]
    report={}
    if full["valid"]:
        model=np.asarray(full["model"])
        w=np.asarray(full["omega"])
        report=spectrum(model,w,x,y,tau,focal)
        report["median_abs_row_diff"]=float(np.median(np.abs(tau[:,1]-tau[:,0])))
        report["full_omega"]=full["omega"]
        report["full_R"]=model[:3].tolist()
        report["gyro_omega"]=gyro["omega"]
    for name in ("common","differential","shrink_common"):
        tick=perf_counter()
        if start is not None:
            r,t,w,status=evaluate_mode(name,start,x,y,tau,focal)
            ok=np.isfinite([*r.ravel(),*t,*w.ravel()]).all()
        else:
            ok=False
            status=0
        ms=(perf_counter()-tick)*1000
        angles=release.evaluate_R_t(gt[0],gt[1],r,t) if ok and gt is not None else (180.,180.)
        values.append(dict(**info,method=name,rotation=angles[0],translation_axis=angles[1],truth_available=gt is not None,
                           model=np.vstack((r,t)).tolist() if ok else None,omega=w.tolist() if ok else None,
                           status=status,valid=bool(ok),ms=ms))
    tmp=dest.with_suffix(".partial")
    tmp.write_text(json.dumps(dict(fits=values,conditioning=report),allow_nan=False)+"\n")
    tmp.replace(dest)


def run(a):
    cam="cam1"
    seq=a.sequence
    view=a.output/"views"/cam
    setup_view(a.data,view,cam,seq)
    mocap=_load_mocap(str(a.data/f"dataset-seq{seq}/mav0/mocap0/data.csv"))
    for gap in [10,20]:
        ds=TumRS(str(view),sequences=[seq],strides=[gap],max_pairs=100)
        tag=f"seq{seq}/{cam}/stride{gap}"
        dst=a.output/tag
        dst.mkdir(parents=True,exist_ok=True)
        with h5py.File(a.cache/tag/"acs.h5","r") as cache:
            original=json.loads((a.full/tag/"config.json").read_text())
            assert original["extractor"]==json.loads(cache.attrs["config"]) and cache.attrs["complete"]
            cfg=dict(full=original,common_prior=.01,finite_difference_rad=1e-6,scales=SCALES,
                     code_sha=sha256(Path(__file__).read_bytes()).hexdigest())
            payload=json.dumps(cfg,indent=2)+"\n"
            meta=dst/"config.json"
            if meta.exists() and meta.read_text()!=payload:
                raise ValueError(meta)
            meta.write_text(payload)
            jobs=[]
            for i in range(1 if a.smoke else 100):
                dest=dst/f"{i:03d}.json"
                if dest.exists():
                    continue
                entry=cache["acs"][str(i)]
                ac=entry[:]
                x,y=bearings(ac[:,:2]),bearings(ac[:,2:4])
                rows=np.stack([cv2.fisheye.distortPoints(z[:,:2,None].transpose(0,2,1).copy(),ds.K_dist,ds.dist)[:,0,1] for z in (x,y)],axis=1)
                tau=(rows-511.5)/1024
                ref=json.loads((a.solvers/tag/"MSAC"/f"{i:03d}-ac_rs_7direct.json").read_text())
                records={v["method"]:v for v in json.loads((a.full/tag/f"{i:03d}.json").read_text())}
                full=records["physical"]
                ts=[full["source_ns"],full["target_ns"]]
                assert [int(entry.attrs[k].split("_")[1]) for k in ("id1","id2")]==ts==[ref["source_ns"],ref["target_ns"]]
                gt=truth_at(ts,mocap,ds.T_cam_imu,CENTER_NS)
                info={k:full[k] for k in ("sequence","camera","stride","pair","source_ns","target_ns","initial_solver_ms","match_ms","match_gpu","n_acs")}
                start=np.asarray(ref["model"])[:4] if ref["valid"] else None
                jobs.append((info,start,full,records["gyro_rates"],x,y,tau,ds.K_undist.diagonal()[:2],gt,dest))
        with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context("fork")) as pool:
            for n,_ in enumerate(pool.map(fit,jobs),1):
                if n%25==0 or a.smoke: print(tag,n,flush=True)
        if a.smoke:return


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--cache",type=Path,default=Path("outputs/rsvi-roma"))
    p.add_argument("--full",type=Path,default=Path("outputs/rsvi-fit-bearings"))
    p.add_argument("--solvers",type=Path,default=Path("outputs/rsvi-solver"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
