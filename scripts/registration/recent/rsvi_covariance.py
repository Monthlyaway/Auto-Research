"""Propagate each matcher covariance through central and row-dependent epipolar geometry."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import cv2
import h5py
import numpy as np
from scipy.optimize import least_squares

from openloris_office import digest, freeze
from rsvi_affine_tangent import gradients, row_value_grad
from rsvi_angular_modes import pose_at
from rsvi_solve import CENTER_NS, TumRS, _load_mocap, release, truth_at
from rsvi_two_frame import RATE_SCALE, SCALES, bearings, robust_residual, tangent_basis

VARIANTS=(("central_identity","identity","central"),("central_cov","full","central"),
          ("angular_identity","identity","angular"),("angular_cov","full","angular"),
          ("angular_trace","trace","angular"),("angular_shuffle","shuffled","angular"),
          ("fixed_rows_cov","full","fixed_rows"))


def point_variance(gx,gy,cov):
    return np.maximum(np.einsum("ni,nij,nj->n",gx,cov[:,0],gx)+np.einsum("ni,nij,nj->n",gy,cov[:,1],gy),1e-24)


def fit(start,x,y,tau,grad,focal,cov,mode,rate_scale=RATE_SCALE,rate_mean=None):
    r0=start[:3]
    t0=start[3]/np.linalg.norm(start[3])
    basis=tangent_basis(t0)
    central=mode=="central"
    grad=np.zeros_like(grad) if mode!="angular" else grad
    zero=np.zeros((2,3))
    mean=zero if rate_mean is None else np.asarray(rate_mean).reshape(2,3)
    fixed=not central and rate_scale==0
    _,gx,gy=gradients(r0,t0,zero,x,y,tau,grad,focal)
    ratio=np.median(point_variance(gx,gy,cov)/np.maximum(np.sum(gx**2+gy**2,axis=1),1e-24))
    scaled=cov/ratio
    def fun(v,cut):
        r,t=pose_at(v,r0,t0,basis)
        if central:
            right=np.cross(t,x@r.T)
            left=np.cross(y,t)@r
            value=np.einsum("ij,ij->i",y,right)
            dx,dy=left[:,:2]/focal,right[:,:2]/focal
        else:
            motion=mean if fixed else v[5:].reshape(2,3)
            value,dx,dy=gradients(r,t,motion,x,y,tau,grad,focal)
        e=value/np.sqrt(point_variance(dx,dy,scaled))
        data=robust_residual(e[:,None],cut)
        return data if central or fixed else np.r_[data,(v[5:]-mean.ravel())/rate_scale]
    p=np.zeros(5 if central or fixed else 11)
    if len(p)>5:p[5:]=mean.ravel().clip(-.3,.3)
    bounds=np.r_[np.full(5,np.inf),np.full(len(p)-5,.3)]
    for cut in SCALES:
        solved=least_squares(fun,p,args=(cut,),bounds=(-bounds,bounds),max_nfev=30,xtol=1e-6,ftol=1e-6,gtol=1e-6)
        p=solved.x
    r,t=pose_at(p,r0,t0,basis)
    motion=mean.ravel() if fixed else p[5:]
    return np.vstack((r,t)),float(ratio),motion.tolist()


def solve(job):
    info,ac,precision,intrinsic,shape,truth,start,dst,reference=job
    k,kd,dist=intrinsic
    x,y=bearings(ac[:,:2]),bearings(ac[:,2:4])
    tau,grad=row_value_grad(x,y,k,kd,dist)
    eig=np.linalg.eigvalsh(precision)
    assert np.isfinite(eig).all() and eig.min()>0
    # The common network-side length cancels when the median incidence variance is normalized.
    aspect=np.asarray(shape)/max(shape)
    full=np.linalg.inv(precision)*aspect[:,None]*aspect[None,:]
    identity=np.broadcast_to(np.eye(2),full.shape)
    trace=full.trace(axis1=-2,axis2=-1)/2
    covs=dict(full=full,identity=identity,trace=trace[...,None,None]*np.eye(2),
              shuffled=full[np.random.default_rng(811+info["pair"]).permutation(len(x))])
    rows=[]
    for name,kind,mode in VARIANTS:
        tic=perf_counter()
        model=None;ratio=None;omega=None
        if start is not None:
            model,ratio,omega=fit(start,x,y,tau,grad,k.diagonal()[:2],covs[kind],mode)
        ms=1000*(perf_counter()-tic)
        valid=model is not None and np.isfinite(model).all()
        if name=="central_identity" and reference is not None:
            assert reference["valid"]==valid
            if valid:np.testing.assert_allclose(model,reference["model"],atol=2e-5,rtol=0)
        rot,axis=release.evaluate_R_t(*truth[:2],model[:3],model[3]) if valid and truth is not None else (180.,180.)
        rows.append(dict(method=name,valid=bool(valid),model=model.tolist() if valid else None,rotation=rot,translation_axis=axis,
                         ms=ms,median_variance_ratio=ratio,omega=omega))
    tmp=dst.with_suffix(".partial")
    tmp.write_text(json.dumps(dict(info,rows=rows,min_precision=eig.min(),max_precision=eig.max(),
                              median_condition=np.median(eig[...,1]/eig[...,0])),allow_nan=False)+"\n")
    tmp.replace(dst)


def run(a):
    root=Path("outputs/rsvi-romav2")
    seq=a.sequence
    mocap=_load_mocap(f"data/tum-rsvi/dataset-seq{seq}/mav0/mocap0/data.csv")
    for cam in ("cam1","cam0"):
        for gap in (10,20):
            tag=f"seq{seq}/{cam}/stride{gap}"
            folder=a.output/tag
            folder.mkdir(exist_ok=True,parents=True)
            ds=TumRS(str(Path("outputs/rsvi-fit-romav2/views")/cam),sequences=[seq],strides=[gap],max_pairs=100)
            jobs=[]
            with h5py.File(root/tag/"acs.h5") as f:
                cfg=json.loads(f.attrs["config"])
                assert f.attrs["complete"] and len(cfg["pairs"])==len(ds)==100
                freeze(folder/"config.json",dict(matcher=cfg,derivative=digest(Path(gradients.__code__.co_filename)),
                       estimator=digest(Path(__file__)),input_size=[ds.width,ds.height],variants=VARIANTS,workers=a.workers))
                for i,ids in enumerate(cfg["pairs"]):
                    dst=folder/f"{i:03d}.json"
                    if dst.exists():continue
                    e=f["acs"][str(i)]
                    assert ids==[e.attrs["id1"],e.attrs["id2"]]==[ds.data[i]["id1"],ds.data[i]["id2"]]
                    diag=f["diagnostics"][str(i)]
                    prec=np.stack([diag[key][:] for key in ("precision_a","precision_b")],axis=1).astype(float)
                    start_file=Path("outputs/rsvi-romav2-solver")/tag/"MSAC"/f"{i:03d}-ac_rs_7direct.json"
                    base=json.loads(start_file.read_text())
                    stamps=[int(s.split("_")[1]) for s in ids]
                    assert stamps==[base["source_ns"],base["target_ns"]]
                    truth=truth_at(stamps,mocap,ds.T_cam_imu,CENTER_NS if cam=="cam1" else 0.)
                    info=dict(sequence=seq,camera=cam,stride=gap,pair=i,ids=ids,truth_available=truth is not None,
                              match_ms=base["match_ms"],initial_ms=base["solver_ms"],gpu=base["gpu"])
                    audit=None
                    if i==0:
                        ref=json.loads((Path("outputs/rsvi-fit-romav2")/tag/f"{i:03d}.json").read_text())
                        audit=next(v for v in ref if v["method"]=="pose_only")
                    jobs.append((info,e[:],prec,(ds.K_undist,ds.K_dist,ds.dist),(ds.width,ds.height),truth,
                                 np.asarray(base["model"])[:4] if base["valid"] else None,dst,audit))
                    if a.smoke:break
            with ProcessPoolExecutor(a.workers) as pool:
                for _ in pool.map(solve,jobs):pass
            if a.smoke:
                print(tag,"smoke",flush=True)
                return
            assert len(list(folder.glob("???.json")))==100
            (folder/"complete").write_text("100\n")
            print(tag,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-covariance"))
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--workers",type=int,default=6)
    cv2.setNumThreads(1)
    run(p.parse_args())
