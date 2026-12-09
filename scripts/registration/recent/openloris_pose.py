"""Test two-image angular refinement and a calibrated planar-motion control."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import poselib
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from openloris_office import digest, freeze
from rsvi_density import weighted_fit
from rsvi_gap_cheirality import decompose
from rsvi_gap_matches import RoMaV2
from romav2.geometry import estimate_pose_cv2_ransac
from rsvi_solve import release
from rsvi_two_frame import SCALES, bearings, refine, robust_residual


def signed_pixels(model,x,y,focal):
    right=np.cross(model[3],x@model[:3].T)
    left=np.cross(y,model[3])@model[:3]
    den=np.sqrt(np.sum((right[:,:2]/focal)**2+(left[:,:2]/focal)**2,axis=1))
    return np.einsum("ij,ij->i",right,y)/np.maximum(den,1e-12)


def planar(x,y,focal,base_from_color,seed):
    # Rotating base axes (x forward, z up) into solver axes (y up).
    align=np.array([[0,1,0],[0,0,1],[1,0,0]])@base_from_color[:3,:3]
    a,b=x@align.T,y@align.T
    a=a/np.linalg.norm(a,axis=1,keepdims=True)
    b=b/np.linalg.norm(b,axis=1,keepdims=True)
    rng=np.random.default_rng(seed)
    best=np.inf
    initial=None
    for _ in range(128):
        idx=rng.choice(len(x),2,replace=False)
        for pose in poselib.relpose_upright_planar_2pt(a[idx],b[idx]):
            if not np.isfinite(pose.R).all() or not np.isfinite(pose.t).all(): continue
            m=np.vstack((align.T@pose.R@align,align.T@pose.t))
            e=signed_pixels(m,x,y,focal)
            score=np.minimum(e**2,1.).sum()
            if score<best:
                best=score
                initial=np.array([np.arctan2(pose.R[0,2],pose.R[0,0]),np.arctan2(pose.t[2],pose.t[0])])
    if initial is None: return None
    def model(z):
        r=Rotation.from_rotvec([0.,z[0],0.]).as_matrix()
        return np.vstack((align.T@r@align,align.T@np.array([np.cos(z[1]),0.,np.sin(z[1])])))
    def cost(z,scale):
        return robust_residual(signed_pixels(model(z),x,y,focal)[:,None],scale)
    z=initial
    for scale in SCALES:
        z=least_squares(cost,z,args=(scale,),max_nfev=30).x
    return model(z)


def check_planar():
    rng=np.random.default_rng(45)
    xyz=rng.uniform([-2,-2,4],[2,2,8],(120,3))
    extr=np.eye(4)
    align=np.array([[0,1,0],[0,0,1],[1,0,0]])
    # A tilted color camera with the calibrated world vertical in the color chart.
    extr[:3,:3]=align.T@Rotation.from_euler("xz",[.17,-.03]).as_matrix()
    a=align@extr[:3,:3]
    rot=a.T@Rotation.from_euler("y",.09).as_matrix()@a
    t=a.T@np.array([.13,0.,.34])
    dest=xyz@rot.T+t
    x=xyz/xyz[:,2:]
    y=dest/dest[:,2:]
    pred=planar(x,y,np.array([600.,610.]),extr,23)
    np.testing.assert_allclose(rot,pred[:3],atol=1e-7)
    assert abs(pred[3]@t/np.linalg.norm(t))>1-1e-8


def solve(job):
    i,pair,file,dest,k,h,extr=job
    with np.load(file) as data:
        assert list(data["images"])==pair["images"]
        pix=data["pixels"]
        assert pix.shape==(5000,4)
        seed=int(data["seed"])
        match_ms=float(data["match_ms"])
    p,q=pix[:,:2],pix[:,2:]
    f=k.diagonal()[:2]
    x,y=[bearings((v-k[:2,2])/f) for v in (p,q)]
    tau=(pix[:,[1,3]].astype(float)+.5)/h-.5
    order=np.random.default_rng(seed+331).permutation(len(x))
    idx=np.sort(np.random.default_rng(seed+557).choice(len(x),500,replace=False))
    perm=np.random.default_rng(seed+181).permutation(len(idx))
    threshold=.5/(2*np.mean(np.abs(k[:2,:2])))
    def wrap(label,model,t0,start_ms=0.,**extra):
        ok=model is not None and np.isfinite(model).all() and np.linalg.norm(model[3])>1e-12
        return dict(method=label,model=model.tolist() if ok else None,valid=bool(ok),
                    ms=(perf_counter()-t0)*1000,initial_ms=start_ms,**extra)
    tick=perf_counter()
    model=None
    inliers=0
    cv2.setRNGSeed(seed)
    try:
        r,t,mask=estimate_pose_cv2_ransac(p[order],q[order],k,k,threshold)
        model=np.vstack((r,t.ravel()))
        inliers=int(mask.sum())
    except (AssertionError,cv2.error):
        pass
    rows=[wrap("release_5pt",model,tick,inliers=inliers)]
    pp,qq=[(np.linalg.inv(k[:2,:2])@(v[order]-k[None,:2,2]).T).T for v in (p,q)]
    for method,label in ((cv2.RANSAC,"far_5pt"),(cv2.USAC_MAGSAC,"magsac_5pt")):
        tick=perf_counter()
        cv2.setRNGSeed(seed)
        ess,mask=cv2.findEssentialMat(pp,qq,np.eye(3),method=method,threshold=threshold,prob=.99999)
        m,n,_=decompose(ess,pp,qq,mask,1e9)
        rows.append(wrap(label,m,tick,inliers=n))
        if label=="far_5pt":
            start=m
            initial_ms=rows[-1]["ms"]
            replay,count,_=decompose(ess,pp,qq,mask,50.)
            assert (replay is not None)==rows[0]["valid"]
            if replay is not None:
                np.testing.assert_allclose(replay,model,atol=1e-8)
    for name,sel,rows_used,effective in [
        ("central_500",idx,np.zeros((500,2)),500),("physical_500",idx,tau[idx],500),
        ("shuffle_500",idx,tau[idx][perm],500),("central_5000",slice(None),np.zeros_like(tau),5000),
        ("physical_5000",slice(None),tau,5000),("effective500",slice(None),tau,500)]:
        tick=perf_counter()
        m,omega=None,None
        if start is not None:
            if name=="effective500":
                m,w,_=weighted_fit(start,x[sel],y[sel],rows_used,f,np.full(len(rows_used),effective/len(rows_used)))
                omega=w.tolist()
            else:
                m,stats=refine(start,x[sel],y[sel],rows_used,k)
                omega=stats["omega"]
        rows.append(wrap(name,m,tick,initial_ms,omega=omega))
    tick=perf_counter()
    m=planar(x[idx],y[idx],f,extr,seed+941)
    rows.append(wrap("upright_planar_2pt",m,tick))
    tmp=dest.with_suffix(".partial")
    tmp.write_text(json.dumps(dict(i=i,pair=pair,match_ms=match_ms,rows=rows),allow_nan=False)+"\n")
    tmp.replace(dest)


def run(a):
    seq=f"office1-{a.sequence}"
    folder=a.input/seq
    dst=a.output/seq
    dst.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((folder/"selection.json").read_text())
    matcher=json.loads((folder/"match-config.json").read_text())
    freeze(dst/"config.json",dict(selection=cfg,matcher=matcher,solver_sha=digest(Path(__file__)),
           opencv=cv2.__version__,poselib_sha=digest(Path(poselib._core.__file__)),
           refine_sha=digest(Path(refine.__code__.co_filename)),weights_sha=digest(Path(weighted_fit.__code__.co_filename)),
           native_sha=digest(Path(estimate_pose_cv2_ransac.__code__.co_filename)),workers=a.workers))
    if a.smoke: check_planar()
    if not a.smoke: assert (folder/"match.complete").read_text().strip()=="256"
    tasks=[]
    for i,pair in enumerate(cfg["pairs"][:1] if a.smoke else cfg["pairs"]):
        target=dst/f"{i:03d}.json"
        if not target.exists():
            tasks.append((i,pair,folder/f"{i:03d}.npz",target,np.asarray(cfg["k"]),cfg["size"][1],np.asarray(cfg["base_from_color"])))
    with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context("fork")) as pool:
        for j,_ in enumerate(pool.map(solve,tasks),1):
            if j%32==0 or a.smoke: print(seq,j,flush=True)
    if not a.smoke:
        assert len(list(dst.glob("???.json")))==256
        (dst/"complete").write_text("256\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--input",type=Path,default=Path("outputs/openloris-rs"))
    p.add_argument("--output",type=Path,default=Path("outputs/openloris-solvers"))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
