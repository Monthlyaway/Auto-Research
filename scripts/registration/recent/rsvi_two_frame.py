"""Estimate angular motion within two rolling exposures from matched bearings."""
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

from rsvi_solve import CENTER_NS, TumRS, release, setup_view, truth_at, _load_mocap

READOUT = 1024 * 29.4737e-6
SCALES = (3., 1.)
RATE_SCALE = .075


def bearings(xy):
    return np.column_stack((xy,np.ones(len(xy))))


def tangent_basis(axis):
    u = np.eye(3)[np.argmin(np.abs(axis))]
    u = u - (axis@u)*axis
    u /= np.linalg.norm(u)
    return np.column_stack((u,np.cross(axis,u)))


def robust_residual(pixels, scale):
    # Squaring these signed residuals yields the Cauchy loss per point.
    squared=np.sum(pixels**2,axis=1)
    factor=np.ones_like(squared)
    use=squared>1e-15
    factor[use]=scale*np.sqrt(np.log1p(squared[use]/scale**2)/squared[use])
    return (pixels*factor[:,None]).ravel()


def pnp(x, y, depth, k):
    xyz=x*depth[:,None]
    pixels=y[:,:2]*k.diagonal()[:2]+k[:2,2]
    if len(x)<6:
        return None
    cv2.setRNGSeed(23)
    ok,r,t,idx=cv2.solvePnPRansac(xyz,pixels,k,None,iterationsCount=500,reprojectionError=1.5,
                                  confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or idx is None or len(idx)<6:
        return None
    take=idx.ravel()
    r,t=cv2.solvePnPRefineLM(xyz[take],pixels[take],k,None,r,t)
    return np.vstack((cv2.Rodrigues(r)[0],t.ravel()))


def refine(start,x,y,tau,k,depth=None,fixed=None):
    r0=start[:3]
    t0=start[3].copy()
    if depth is None:
        t0/=np.linalg.norm(t0)
        basis=tangent_basis(t0)
    offset=5 if depth is None else 6
    use_rows=np.any(tau)
    free=fixed is None and use_rows
    n=offset+6*free
    p=np.zeros(n)
    lo,hi=np.full(n,-np.inf),np.full(n,np.inf)
    if free:
        lo[offset:],hi[offset:]=-.3,.3
    focal=k.diagonal()[:2]

    def unpack(v):
        r=Rotation.from_rotvec(v[:3]).as_matrix()@r0
        if depth is None:
            t=t0+basis@v[3:5]
            t=t/np.linalg.norm(t)
        else:
            t=t0+v[3:6]
        return r,t

    def residual(v,scale):
        r,t=unpack(v)
        if use_rows:
            w=v[offset:].reshape(2,3) if free else fixed
            dr0=Rotation.from_rotvec(-tau[:,0,None]*w[0])
            dr1=Rotation.from_rotvec(-tau[:,1,None]*w[1])
            u, b=dr0.apply(x),dr1.apply(y)
        else:
            u,b=x,y
        if depth is None:
            # Fixed observed row times. Map the line gradients back into each
            # observed pinhole chart before pixel-unit Sampson normalization.
            right=np.cross(t,u@r.T)
            left=np.cross(b,t)@r
            signed=np.einsum("ij,ij->i",b,right)
            if use_rows:
                right=dr1.apply(right,inverse=True)
                left=dr0.apply(left,inverse=True)
            denom=np.sqrt(np.sum((right[:,:2]/focal)**2+(left[:,:2]/focal)**2,axis=1))
            errors=(signed/np.maximum(denom,1e-12))[:,None]
        else:
            projected=(u*depth[:,None])@r.T+t
            if use_rows:
                projected=dr1.apply(projected,inverse=True)
            errors=(projected[:,:2]/np.maximum(projected[:,2:],1e-4)-y[:,:2])*focal
        data=robust_residual(errors,scale)
        return np.r_[data,v[offset:]/RATE_SCALE] if free else data

    initial=float(np.sum(residual(p,1.)**2))
    evaluations=0
    for scale in SCALES:
        fit=least_squares(residual,p,args=(scale,),bounds=(lo,hi),max_nfev=30,
                          xtol=1e-6,ftol=1e-6,gtol=1e-6)
        p=fit.x
        evaluations+=fit.nfev
    w=p[offset:].reshape(2,3) if free else np.zeros((2,3)) if fixed is None else fixed
    r,t=unpack(p)
    return np.vstack((r,t)),dict(initial=initial,final=float(np.sum(fit.fun**2)),evaluations=evaluations,
                                 status=fit.status,omega=w.tolist(),bound_hit=bool(np.any(np.abs(w)>=.2999)))


def run_pair(job):
    info,acs,k,physical,rect,gyro,truth,start,depth,out=job
    x,y=bearings(acs[:,:2]),bearings(acs[:,2:4])
    zeros=np.zeros_like(physical)
    variants=[]
    cam=info["camera"]
    if depth is None:
        shuffled=physical[np.random.default_rng(811+info["pair"]).permutation(len(x))]
        variants=[("pose_only",zeros,None),("physical" if cam=="cam1" else "false_rolling",physical,None)]
        if cam=="cam1":
            variants.extend([("rectified",rect,None),("permuted",shuffled,None),("gyro_rates",physical,gyro)])
    else:
        good=np.isfinite(depth)&(depth>0)
        x,y,depth,zeros,physical=x[good],y[good],depth[good],zeros[good],physical[good]
        info["depth_points"]=len(x)
        variants=[("depth_pnp",zeros,None),("depth_pose_only",zeros,None),
                  ("depth_physical" if cam=="cam1" else "depth_false_rolling",physical,None),
                  ("constant_depth",zeros,None)]
    records=[]
    for name,tau,fixed in variants:
        begin=perf_counter()
        result=None
        diagnostics={}
        if depth is None:
            pose=start
            z=None
        else:
            z=np.full_like(depth,np.median(depth)) if name=="constant_depth" and len(depth) else depth
            pose=pnp(x,y,z,k)
        if pose is not None and np.linalg.norm(pose[3])>1e-12:
            if name in ("depth_pnp","constant_depth"):
                result=pose
            else:
                result,diagnostics=refine(pose,x,y,tau,k,z,fixed)
        ms=(perf_counter()-begin)*1000
        valid=result is not None and np.isfinite(result).all() and np.linalg.norm(result[3])>1e-12
        angles=release.evaluate_R_t(truth[0],truth[1],result[:3],result[3]) if valid and truth is not None else (180.,180.)
        records.append(dict(**info,method=name,ms=ms,truth_available=truth is not None,
                            rotation=angles[0],translation_axis=angles[1],valid=bool(valid),
                            model=result.tolist() if valid else None,**diagnostics))
    tmp=out.with_suffix(".partial")
    tmp.write_text(json.dumps(records,allow_nan=False)+"\n")
    tmp.replace(out)


def run(a):
    seq=a.sequence
    sensor=a.data/f"dataset-seq{seq}/mav0"
    mocap=_load_mocap(str(sensor/"mocap0/data.csv"))
    imu=np.loadtxt(sensor/"imu0/data.csv",delimiter=",",usecols=(0,1,2,3))
    for cam in ("cam1","cam0"):
        view=a.output/"views"/cam
        setup_view(a.data,view,cam,seq)
        for stride in (10,20):
            tag=f"seq{seq}/{cam}/stride{stride}"
            folder=a.output/tag
            folder.mkdir(parents=True,exist_ok=True)
            ds=TumRS(str(view),sequences=[seq],strides=[stride],max_pairs=100)
            with h5py.File(a.cache/tag/"acs.h5","r") as f:
                assert f.attrs["complete"] and len(f["acs"])==100
                extractor=json.loads(f.attrs["config"])
                cfg=dict(scales=SCALES,readout_s=READOUT,angular_prior_rad=RATE_SCALE,
                         code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),extractor=extractor,
                         workers=a.workers,scipy=__import__("scipy").__version__,opencv=cv2.__version__,
                         depth=json.loads((a.depth/tag/"config.json").read_text()) if a.depth else None)
                meta=folder/"config.json"
                payload=json.dumps(cfg,indent=2)+"\n"
                if meta.exists() and meta.read_text()!=payload:
                    raise ValueError(meta)
                meta.write_text(payload)
                jobs=[]
                for i,ids in enumerate(extractor["pairs"]):
                    out=folder/f"{i:03d}.json"
                    if out.exists():
                        continue
                    e=f["acs"][str(i)]
                    raw=json.loads((a.solvers/tag/"MSAC"/f"{i:03d}-ac_rs_7direct.json").read_text())
                    ts=[int(value.split("_")[1]) for value in ids]
                    assert ids==[e.attrs["id1"],e.attrs["id2"]] and ts==[raw["source_ns"],raw["target_ns"]]
                    arr=e[:]
                    physical=[]
                    for j in [0,1]:
                        xy=arr[:,2*j:2*j+2]
                        distorted=cv2.fisheye.distortPoints(xy[:,None].copy(),ds.K_dist,ds.dist)
                        physical.append((distorted[:,0,1]-511.5)/1024)
                    omega=np.array([[np.interp(t+CENTER_NS,imu[:,0],imu[:,c]) for c in [1,2,3]] for t in ts])
                    gyro=-READOUT*(omega@ds.T_cam_imu[:3,:3].T)
                    depth=None
                    depth_ms=None
                    if a.depth:
                        with np.load(a.depth/tag/f"{i:03d}.npz") as dep:
                            assert list(dep["ids"])==ids and str(dep["point_sha"])==sha256(arr[:,:6].tobytes()).hexdigest()
                            depth=dep["depth"]
                            depth_ms=float(dep["ms"])
                    truth=truth_at(ts,mocap,ds.T_cam_imu,CENTER_NS if cam=="cam1" else 0.)
                    info=dict(sequence=seq,camera=cam,stride=stride,pair=i,source_ns=ts[0],target_ns=ts[1],
                              match_ms=raw["match_ms"],match_gpu=raw["gpu"],n_acs=len(arr),depth_ms=depth_ms,
                              initial_solver_ms=raw["solver_ms"] if depth is None else 0)
                    start=np.asarray(raw["model"])[:4] if raw["valid"] else None
                    jobs.append((info,arr,ds.K_undist,np.stack(physical,axis=1),arr[:,4:6],gyro,truth,start,depth,out))
                    if a.smoke:
                        break
            with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context("fork")) as pool:
                for n,_ in enumerate(pool.map(run_pair,jobs),1):
                    if n%25==0 or a.smoke:
                        print(tag,n,flush=True)
            if a.smoke:
                return


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--cache",type=Path,default=Path("outputs/rsvi-roma"))
    p.add_argument("--solvers",type=Path,default=Path("outputs/rsvi-solver"))
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--depth",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
