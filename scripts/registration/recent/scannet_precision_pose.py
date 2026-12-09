"""Evaluate identical-start conditional weighting and central camera controls on ScanNet."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from openloris_office import digest, freeze
from rsvi_covariance import fit
from rsvi_two_frame import bearings
from scannet_precision_match import OUT, PARENT, PRESETS, ROOT
from romav2.geometry import estimate_pose_cv2_ransac

SOLVE=Path("outputs/scannet-precision-solvers")
MODES=("symmetric_identity","identity","cov","shuffle","angular_cov")


def work(job):
    i,key,preset,dst=job
    file=f"{i:04d}.npz"
    with np.load(PARENT/file) as old,np.load(OUT/preset/file) as z:
        assert str(z["parent_sha"])==digest(PARENT/file)
        np.testing.assert_array_equal(key,z["key"])
        np.testing.assert_array_equal(key,old["key"])
        np.testing.assert_array_equal(z["idx"],old["idx"])
        p,q,idx,seed,k,scales,size=z["p"],z["q"],z["idx"],int(z["seed"]),old["k"],old["scales"],old["size"]
        np.testing.assert_array_equal(size[0],size[1])
        prec=z["precision"].astype(float)
        ms=float(z["match_ms"])
    assert len(p)==len(q)==5000 and len(idx)==500 and np.isfinite(prec).all()
    mats=[]
    for s in scales:
        kk=k.copy()
        kk[:2]*=s
        mats.append(kk)
    f=k.diagonal()[:2]
    threshold=.5/sum(np.abs(m[:2,:2]).mean() for m in mats)
    x,y=[bearings((v[idx]-kk[:2,2])/kk.diagonal()[:2]) for v,kk in zip((p,q),mats,strict=True)]
    tau=np.column_stack([(v[idx,1]+.5)/(shape[1]*s)-.5 for v,shape,s in zip((p,q),size,scales,strict=True)])
    grad=np.zeros((len(x),2,2))
    grad[:,:,1]=1/size[:,1]
    eye=np.tile(np.eye(2),(len(x),2,1,1))
    identity=eye.copy()
    aspect=size[0]/max(size[0])
    if preset=="scannet1500":
        full=np.linalg.inv(prec)*aspect[:,None]*aspect[None,:]
        earlier=json.loads((Path("outputs/scannet1500-solvers/romav2")/f"{i:04d}.json").read_text())
        assert earlier["key"]==key.tolist()
        replay={r["trial"]:r["model"] for r in earlier["rows"] if r["method"]=="all_native"}
    else:
        identity[:,0]=0
        full=np.zeros_like(eye)
        full[:,1]=np.linalg.inv(prec)*aspect[:,None]*aspect[None,:]
    covs=dict(symmetric_identity=eye,identity=identity,cov=full,angular_cov=full,shuffle=full[np.random.default_rng(seed+811).permutation(len(full))])
    rng=np.random.RandomState(seed+331)
    order=np.arange(len(p))
    rows=[]
    for trial in range(5):
        tic=perf_counter()
        order=order[rng.permutation(len(order))]
        cv2.setRNGSeed(seed+trial)
        start=None
        try:
            v=estimate_pose_cv2_ransac(p[order],q[order],*mats,threshold,conf=.99999)
            if v is not None:
                rot,t,_=v
                if np.isfinite(rot).all() and np.isfinite(t).all() and np.linalg.norm(t)>1e-12:start=np.vstack((rot,t.ravel()))
        except (cv2.error,AssertionError):pass
        init_ms=1000*(perf_counter()-tic)
        if preset=="scannet1500":
            assert (start is None)==(replay[trial] is None)
            if start is not None:np.testing.assert_allclose(start,replay[trial],atol=1e-9,rtol=0)
        rows.append(dict(method="native",trial=trial,model=start.tolist() if start is not None else None,fit_ms=0.,initial_ms=init_ms))
        for mode in MODES:
            if preset=="scannet1500" and mode=="identity":
                r=next(r for r in rows if r["trial"]==trial and r["method"]=="symmetric_identity")
                rows.append(dict(r,method=mode))
                continue
            tic=perf_counter()
            m=fit(start,x,y,tau,grad,f,covs[mode],"angular" if mode=="angular_cov" else "central")[0] if start is not None else None
            rows.append(dict(method=mode,trial=trial,model=m.tolist() if m is not None else None,fit_ms=1000*(perf_counter()-tic),initial_ms=init_ms))
    freeze(dst,dict(i=i,key=key.tolist(),preset=preset,rows=rows,match_ms=ms))


def run(a):
    cell=OUT/a.preset
    cfg=json.loads((cell/"config.json").read_text())
    out=SOLVE/a.preset
    out.mkdir(exist_ok=True,parents=True)
    freeze(out/"config.json",dict(matcher=cfg,code=digest(Path(__file__)),fit=digest(Path(fit.__code__.co_filename)),
        native=digest(Path(estimate_pose_cv2_ransac.__code__.co_filename)),opencv=cv2.__version__,modes=MODES))
    with np.load(ROOT/"test.npz") as z:keys=z["name"]
    if not a.smoke:assert int((cell/"complete").read_text())==len(keys)==1500
    jobs=[]
    for i,key in enumerate(keys):
        dst=out/f"{i:04d}.json"
        if not dst.exists():jobs.append((i,key,a.preset,dst))
    if a.smoke:
        if jobs:work(jobs[0])
        print(a.preset,"smoke",flush=True)
        return
    with ProcessPoolExecutor(5) as pool:
        for j,_ in enumerate(pool.map(work,jobs)):
            if j%150==0:print(a.preset,j,flush=True)
    assert len(list(out.glob("????.json")))==1500
    (out/"complete").write_text("1500\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("preset",choices=PRESETS)
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
