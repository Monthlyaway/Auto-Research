"""Constrain the angular readout fit with local derivatives in physical row time."""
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

from rsvi_angular_modes import pose_at
from rsvi_initialization import physical_rows
from rsvi_solve import CENTER_NS, TumRS, release, setup_view, truth_at, _load_mocap
from rsvi_two_frame import RATE_SCALE, SCALES, bearings, robust_residual, tangent_basis


def row_value_grad(x,y,k,kd,dist):
    tau=physical_rows(x,y,kd,dist)
    grad=np.empty((len(x),2,2))
    step_px=.01
    for j in range(2):
        delta=np.zeros(3)
        delta[j]=step_px/k[j,j]
        grad[:,:,j]=(physical_rows(x+delta,y+delta,kd,dist)-physical_rows(x-delta,y-delta,kd,dist))/(2*step_px)
    return tau,grad


def gradients(r,t,w,x,y,tau,row_grad,focal):
    a=Rotation.from_rotvec(-tau[:,0,None]*w[0])
    b=Rotation.from_rotvec(-tau[:,1,None]*w[1])
    src=a.apply(x)
    dst=b.apply(y)
    lum=np.cross(t,src@r.T)
    lsrc=np.cross(dst,t)@r
    val=np.einsum("ij,ij->i",dst,lum)
    gx=a.apply(lsrc,inverse=True)[:,:2]/focal
    gy=b.apply(lum,inverse=True)[:,:2]/focal
    dxdt=np.einsum("ij,ij->i",np.cross(-w[0],src),lsrc)
    dydt=np.einsum("ij,ij->i",np.cross(-w[1],dst),lum)
    return val,gx+row_grad[:,0]*dxdt[:,None],gy+row_grad[:,1]*dydt[:,None]


def check_derivatives(r,t,w,x,y,k,kd,dist,jac):
    tau,dr=row_value_grad(x,y,k,kd,dist)
    focal=k.diagonal()[:2]
    _,gx,gy=gradients(r,t,w,x,y,tau,dr,focal)
    def incidence(s,d):
        times=physical_rows(s,d,kd,dist)
        p=Rotation.from_rotvec(-times[:,0,None]*w[0]).apply(s)@r.T
        q=Rotation.from_rotvec(-times[:,1,None]*w[1]).apply(d)
        return np.einsum("ij,ij->i",q,np.cross(t,p))
    step_px=.001
    errors=[]
    for j in range(2):
        a=np.zeros_like(x)
        a[:,j]=step_px/focal[j]
        b=np.zeros_like(y)
        b[:,:2]=step_px*jac[:,:,j]/focal
        for ref,p,q in [(gx[:,j],a,np.zeros_like(y)),(gy[:,j],np.zeros_like(x),a),
                        (gx[:,j]+np.sum(gy*jac[:,:,j],axis=1),a,b)]:
            exact=(incidence(x+p,y+q)-incidence(x-p,y-q))/(2*step_px)
            errors.append(float(np.max(np.abs(exact-ref))))
            np.testing.assert_allclose(exact,ref,atol=1e-8,rtol=1e-5)
    return max(errors)


def estimate(start,x,y,tau,grad,focal,jac,radius):
    r0=start[:3]
    t0=start[3]/np.linalg.norm(start[3])
    basis=tangent_basis(t0)
    def calc(p):
        r,t=pose_at(p,r0,t0,basis)
        w=p[5:].reshape(2,3)
        val,gx,gy=gradients(r,t,w,x,y,tau,grad,focal)
        scale=np.sqrt(np.sum(gx*gx+gy*gy,axis=1)).clip(min=1e-12)
        slope=gx+np.einsum("nji,nj->ni",jac,gy)
        return (val/scale)[:,None],slope/scale[:,None]
    def fun(p,scale):
        point,slope=calc(p)
        parts=[robust_residual(point,scale),p[5:]/RATE_SCALE]
        if radius:parts.append(robust_residual(radius*slope,scale))
        return np.concatenate(parts)
    p=np.zeros(11)
    lo=np.r_[np.full(5,-np.inf),np.full(6,-.3)]
    for scale in SCALES:
        opt=least_squares(fun,p,args=(scale,),bounds=(lo,-lo),max_nfev=30,xtol=1e-6,ftol=1e-6,gtol=1e-6)
        p=opt.x
    r,t=pose_at(p,r0,t0,basis)
    point,slope=calc(p)
    return np.vstack((r,t)),dict(status=int(opt.status),omega=p[5:].reshape(2,3).tolist(),
                            median_abs_px=float(np.median(np.abs(point))),
                            median_slope=float(np.median(np.linalg.norm(slope,axis=1))))


def solve(job):
    info,acs,intrinsics,truth,pose,dest=job
    k,kd,dist=intrinsics
    focal=k.diagonal()[:2]
    x,y=bearings(acs[:,:2]),bearings(acs[:,2:4])
    tau,grad=row_value_grad(x,y,k,kd,dist)
    j_norm=acs[:,[6,9,7,10]].reshape(-1,2,2)
    jac=j_norm*focal[None,:,None]/focal[None,None,:]
    check=None
    if info["pair"] in (0,25,50,75) and pose is not None and len(x):
        sub=slice(0,min(32,len(x)))
        w=np.array([[.04,-.08,.10],[.09,.07,-.03]])
        check=check_derivatives(pose[:3],pose[3]/np.linalg.norm(pose[3]),w,x[sub],y[sub],k,kd,dist,jac[sub])
    rng=np.random.default_rng(811+info["pair"])
    perm=jac[rng.permutation(len(x))]
    rows=[]
    for name,radius,matrix in [("point",0,jac),("tangent8",8,jac),("shuffled8",8,perm),
                                ("tangent4",4,jac),("tangent16",16,jac)]:
        tic=perf_counter()
        model,extras=estimate(pose,x,y,tau,grad,focal,matrix,radius) if pose is not None else (None,{})
        ms=(perf_counter()-tic)*1000
        ok=model is not None and np.isfinite(model).all()
        angle=release.evaluate_R_t(truth[0],truth[1],model[:3],model[3]) if ok and truth is not None else (180.,180.)
        rows.append(dict(**info,method=name,rotation=angle[0],translation_axis=angle[1],truth_available=truth is not None,
                         valid=bool(ok),model=model.tolist() if ok else None,gradient_check=check,ms=ms,**extras))
    tmp=dest.with_suffix(".partial")
    tmp.write_text(json.dumps(rows,allow_nan=False)+"\n")
    tmp.replace(dest)


def run(a):
    seq=a.sequence
    cam="cam1"
    root=Path("data/tum-rsvi")
    view=a.output/"views"/cam
    setup_view(root,view,cam,seq)
    mocap=_load_mocap(str(root/f"dataset-seq{seq}/mav0/mocap0/data.csv"))
    for gap in (10,20):
        tag=f"seq{seq}/{cam}/stride{gap}"
        ds=TumRS(str(view),sequences=[seq],strides=[gap],max_pairs=100)
        folder=a.output/tag
        folder.mkdir(parents=True,exist_ok=True)
        with h5py.File(a.cache/tag/"acs.h5") as f:
            cfg=json.loads(f.attrs["config"])
            assert f.attrs["complete"] and len(cfg["pairs"])==100
            init=json.loads((a.solvers/tag/"MSAC/config.json").read_text())
            assert init["extractor"]["pairs"]==cfg["pairs"]
            meta=dict(extractor=cfg,init=init,source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
                      row_step_px=.01,check_step_px=.001,workers=a.workers,scipy=__import__("scipy").__version__,
                      host=__import__("socket").gethostname())
            path=folder/"config.json"
            if path.exists() and json.loads(path.read_text())!=meta:raise ValueError(path)
            path.write_text(json.dumps(meta,indent=2)+"\n")
            jobs=[]
            for i,ids in enumerate(cfg["pairs"][:1] if a.smoke else cfg["pairs"]):
                dst=folder/f"{i:03d}.json"
                if dst.exists():continue
                entry=f["acs"][str(i)]
                raw=json.loads((a.solvers/tag/"MSAC"/f"{i:03d}-ac_rs_7direct.json").read_text())
                ts=[int(v.split("_")[1]) for v in ids]
                assert ids==[entry.attrs["id1"],entry.attrs["id2"]] and ts==[raw["source_ns"],raw["target_ns"]]
                gt=truth_at(ts,mocap,ds.T_cam_imu,CENTER_NS)
                start=np.asarray(raw["model"])[:4] if raw["valid"] else None
                info=dict(sequence=seq,stride=gap,camera=cam,pair=i,source_ns=ts[0],target_ns=ts[1],
                          n_acs=len(entry),match_gpu=cfg["gpu"],match_ms=float(entry.attrs["ms"]),initial_solver_ms=raw["solver_ms"])
                jobs.append((info,entry[:],(ds.K_undist,ds.K_dist,ds.dist),gt,start,dst))
        with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context("fork")) as pool:
            for n,_ in enumerate(pool.map(solve,jobs),1):
                if n%25==0 or a.smoke:print(tag,n,flush=True)
        if a.smoke:return


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--solvers",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--workers",type=int,default=4)
    cv2.setNumThreads(1)
    run(p.parse_args())
