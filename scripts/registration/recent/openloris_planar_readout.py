"""Estimate exposure motion subject to a calibrated two-degree planar central pose."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from openloris_office import digest, freeze
from rsvi_angular_modes import residual
from rsvi_two_frame import RATE_SCALE, SCALES, bearings, robust_residual


def fit(initial, x, y, tau, focal, align, mode):
    yaw0=Rotation.from_matrix(align@initial[:3]@align.T).as_rotvec()[1]
    axis=align@initial[3]
    phi0=np.arctan2(axis[2],axis[0])
    n={"central":0,"yaw":2,"spatial":6}[mode]
    p=np.r_[yaw0,phi0,np.zeros(n)]
    bound=np.r_[[np.inf,np.inf],np.full(n,.3)]
    def model(z):
        r=align.T@Rotation.from_rotvec([0.,z[0],0.]).as_matrix()@align
        t=align.T@np.array([np.cos(z[1]),0.,np.sin(z[1])])
        if n==2:
            w=z[2:,None]*align[1,:]
        elif n==6:
            w=z[2:].reshape(2,3)
        else:
            w=np.zeros((2,3))
        return r,t,w
    r,t,_=model(p)
    np.testing.assert_allclose(initial[:3],r,atol=1e-7)
    np.testing.assert_allclose(initial[3],t,atol=1e-7)
    def cost(z,scale):
        r,t,w=model(z)
        data=residual(r,t,w,x,y,tau,focal)
        return np.r_[robust_residual(data,scale),z[2:]/RATE_SCALE]
    for c in SCALES:
        p=least_squares(cost,p,args=(c,),bounds=(-bound,bound),max_nfev=30,xtol=1e-6,ftol=1e-6,gtol=1e-6).x
    r,t,w=model(p)
    return np.vstack((r,t)),w


def check():
    rng=np.random.default_rng(452)
    a=Rotation.from_euler("xz",[.1,-.13]).as_matrix()
    vertical=a[1]
    r=Rotation.from_rotvec(.1*vertical).as_matrix()
    t=a.T@np.array([.6,0.,.8])
    xyz=rng.uniform([-2,-2,3],[2,2,8],(500,3))
    times=rng.uniform(-.46,.46,(len(xyz),2))
    pts=[]
    for j,(v,w) in enumerate([(xyz,.06),(xyz@r.T+t,-.05)]):
        ray=Rotation.from_rotvec(times[:,j,None]*w*vertical).apply(v)
        pts.append(ray/ray[:,2:])
    initial=np.vstack((Rotation.from_rotvec(.09*vertical).as_matrix(),t))
    m,omega=fit(initial,*pts,times,np.array([600.,600.]),a,"yaw")
    assert np.max(np.abs(r-m[:3]))<.001 and np.linalg.norm(m[3]-t)<.008
    np.testing.assert_allclose(omega@vertical,[.06,-.05],atol=.003)


def solve(job):
    i,pair,cache,reference,align,k,h,dst=job
    old=json.loads(reference.read_text())
    assert old["pair"]==pair and old["i"]==i
    planar,=[r for r in old["rows"] if r["method"]=="upright_planar_2pt"]
    with np.load(cache) as z:
        assert list(z["images"])==pair["images"] and z["pixels"].shape==(5000,4)
        seed=int(z["seed"])
        ids=np.sort(np.random.default_rng(seed+557).choice(5000,500,replace=False))
        pix=z["pixels"][ids]
    times=(pix[:,[1,3]].astype(float)+.5)/h-.5
    f=k.diagonal()[:2]
    x,y=[bearings((pix[:,j:j+2]-k[:2,2])/f) for j in (0,2)]
    shuffle=np.random.default_rng(seed+181).permutation(len(x))
    rows=[]
    for name,mode,tau in [("planar_repeated","central",np.zeros_like(times)),("planar_yaw","yaw",times),
                       ("planar_shuffle","yaw",times[shuffle]),("planar_free_rates","spatial",times)]:
        tick=perf_counter()
        result=omega=None
        if planar["valid"]:
            result,omega=fit(np.asarray(planar["model"]),x,y,tau,f,align,mode)
        ms=(perf_counter()-tick)*1000
        ok=result is not None and np.isfinite(result).all()
        rows.append(dict(method=name,valid=bool(ok),model=result.tolist() if ok else None,
                         omega=omega.tolist() if ok else None,ms=ms,initial_ms=planar["ms"]))
    tmp=dst.with_suffix(".partial")
    tmp.write_text(json.dumps(dict(i=i,pair=pair,match_ms=old["match_ms"],rows=rows),allow_nan=False)+"\n")
    tmp.replace(dst)


def run(a):
    tag=f"office1-{a.sequence}"
    parent=a.root/"openloris-solvers"/tag
    cfg=json.loads((parent/"config.json").read_text())
    assert int((parent/"complete").read_text())==256
    folder=a.root/"openloris-planar-readout"/tag
    folder.mkdir(parents=True,exist_ok=True)
    freeze(folder/"config.json",dict(parent=cfg,source=digest(Path(__file__)),
                        residual=digest(Path(residual.__code__.co_filename)),rate_scale=RATE_SCALE,scales=SCALES))
    sel=cfg["selection"]
    align=np.array([[0,1,0],[0,0,1],[1,0,0]])@np.array(sel["base_from_color"])[:3,:3]
    if a.smoke:check()
    jobs=[]
    for i,pair in enumerate(sel["pairs"][:1] if a.smoke else sel["pairs"]):
        dst=folder/f"{i:03d}.json"
        if dst.exists():continue
        jobs.append((i,pair,a.root/"openloris-rs"/tag/f"{i:03d}.npz",parent/dst.name,
                     align,np.asarray(sel["k"]),sel["size"][1],dst))
    with ProcessPoolExecutor(4) as pool:
        for n,_ in enumerate(pool.map(solve,jobs),1):
            if a.smoke or n%64==0:print(tag,n,flush=True)
    if not a.smoke:
        assert len(list(folder.glob("???.json")))==256
        (folder/"complete").write_text("256\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs"))
    p.add_argument("--sequence",required=True,type=int)
    p.add_argument("--smoke",action="store_true")
    run(p.parse_args())
