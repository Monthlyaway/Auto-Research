"""Estimate central and angular poses with matched start, support and measurement precision."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tarfile
from time import perf_counter

import cv2
import numpy as np

from hot3d_pose import transform
from openloris_office import digest, freeze
from penn_precision_pose import affine_start
from penn_report import score_pose
from rsvi_covariance import fit
from rsvi_solve import release
from rsvi_two_frame import RATE_SCALE, bearings


def solve(job):
    old_file, point_file, aux_file, dst, cfg, gt = job
    old=json.loads(old_file.read_text())
    frames,stream=old["frames"],old["stream"]
    assert old["sequence"]==cfg["clip"]["sequence"]
    with np.load(point_file) as z,np.load(aux_file) as a:
        assert a["parent_sha"].item()==digest(point_file)
        assert z["frames"].tolist()==a["frames"].tolist()==frames
        assert z["stamps"].tolist()==a["stamps"].tolist()==old["stamps"]
        assert str(z["stream"])==str(a["stream"])==stream
        idx=z["idx"]
        np.testing.assert_array_equal(a["idx"],idx)
        f=cfg["focal"]
        xy=np.stack([z[k][idx] for k in ("p","q")],axis=1)
        x,y=[bearings((v.astype(float)-cfg["principal"])/f) for v in xy.transpose(1,0,2)]
        times=z["rows"][idx]
        grad=a["grad"]
        jac=a["jac"]
        full=np.linalg.inv(a["precision"].astype(float))
        seed=int(z["seed"])
        match_ms,aux_ms=float(a["match_ms"]),float(a["aux_ms"])
    assert grad.shape==(500,2,2,2) and np.isfinite(grad).all() and np.linalg.eigvalsh(full).min()>0
    far,=[r for r in old["rows"] if r["method"]=="far"]
    start=np.array(far["model"]) if far["valid"] else None
    focal=np.full(2,f)
    ac=np.zeros((len(x),12))
    ac[:,:4]=np.column_stack((x[:,:2],y[:,:2]))
    ac[:,[6,9,7,10]]=jac.reshape(-1,4)
    ac[:,4:6]=(xy[...,1]+.5)/cfg["size"]-.5
    starts={"far":(start,far["fit_ms"])}
    models=[]
    for name,use_lm in (("7ac_example",False),("7ac_affine_lm",True)):
        assert cfg["size"]==640
        tic=perf_counter()
        model,n=affine_start(ac,f,f/cfg["size"],use_lm)
        ms=1000*(perf_counter()-tic)
        starts[name]=model,ms
        models.append((name,model,ms,0.,{"inliers":n}))
    perm=np.random.default_rng(seed+181).permutation(len(x))
    shuffled=full[np.random.default_rng(seed+811).permutation(len(x))]
    eye=np.broadcast_to(np.eye(2),full.shape)
    trace=full.trace(axis1=-2,axis2=-1)[...,None,None]/2*np.eye(2)
    tau,deriv=times[...,1],grad[...,1,:]
    for name,begin,mode,t,g,cov,prior in (
        ("central_cov","far","central",tau,deriv,full,RATE_SCALE),
        ("angular_cov","far","angular",tau,deriv,full,RATE_SCALE),
        ("angular_010","far","angular",tau,deriv,full,.01),
        ("angular_columns","far","angular",times[...,0],grad[...,0,:],full,RATE_SCALE),
        ("angular_shuffled_times","far","angular",tau[perm],deriv[perm],full,RATE_SCALE),
        ("angular_identity","far","angular",tau,deriv,eye,RATE_SCALE),
        ("angular_trace","far","angular",tau,deriv,trace,RATE_SCALE),
        ("angular_shuffled_cov","far","angular",tau,deriv,shuffled,RATE_SCALE),
        ("7ac_central_cov","7ac_example","central",tau,deriv,full,RATE_SCALE),
        ("7ac_angular_cov","7ac_example","angular",tau,deriv,full,RATE_SCALE),
    ):
        m,init_ms=starts[begin]
        tic=perf_counter()
        model,ratio,omega=fit(m,x,y,t,g,focal,cov,mode,prior) if m is not None else (None,None,None)
        models.append((name,model,init_ms,1000*(perf_counter()-tic),dict(ratio=ratio,omega=omega)))
    # Only score after all candidates have been fitted.
    ref=score_pose(far["model"],gt)
    np.testing.assert_allclose(ref[0],old["baseline_m"],rtol=0,atol=1e-10)
    if ref[0]>0:np.testing.assert_allclose(ref[1:],[far["rotation"],far["translation_axis"]],atol=.0002,rtol=0)
    rows=[]
    for name,m,init_ms,fit_ms,extra in models:
        b,r,axis=score_pose(m,gt)
        rows.append(dict(method=name,valid=m is not None,model=m.tolist() if m is not None else None,
                         rotation=r,translation_axis=axis,initial_ms=init_ms,fit_ms=fit_ms,**extra))
    result={k:v for k,v in old.items() if k!="rows"}
    result.update(rows=rows,match_ms=match_ms,aux_ms=aux_ms)
    tmp=dst.with_suffix(".partial")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(dst)


def run(seq,smoke):
    base,points,aux,out=[Path("outputs")/folder/seq for folder in
        ("hot3d-solvers","hot3d-matches","hot3d-precision","hot3d-precision-solvers")]
    assert all(int((p/"complete").read_text())==96 for p in (base,points,aux))
    cfg=json.loads((points/"config.json").read_text())
    refined=json.loads((aux/"config.json").read_text())
    baseline=json.loads((base/"config.json").read_text())
    assert cfg==refined["matcher"]==baseline["matcher"]
    out.mkdir(parents=True,exist_ok=True)
    freeze(out/"config.json",dict(matcher=cfg,precision=refined,baseline=baseline,code=digest(Path(__file__)),
        fitter=digest(Path(fit.__code__.co_filename)),initial=digest(Path(affine_start.__code__.co_filename)),
        solver=digest(Path(release.pysuperansac.__file__)),priors=[RATE_SCALE,.01],opencv=cv2.__version__))
    with tarfile.open(Path("data/hot3d-clips")/Path(cfg["clip"]["path"]).name,"r:") as tar:
        poses={}
        for i in sorted({i+d for i in cfg["anchors"] for d in (0,*cfg["gaps"])}):
            views=json.load(tar.extractfile(f"{i:06d}.cameras.json"))
            for stream in cfg["streams"]:
                r,t=transform(views[stream]["T_world_from_camera"])
                pose=np.eye(4)
                pose[:3,:3],pose[:3,3]=r,t
                poses[i,stream]=pose
    jobs=[]
    for stream in cfg["streams"]:
        for i in cfg["anchors"]:
            for gap in cfg["gaps"]:
                stem=f"{stream}_{i:03d}_{gap:02d}"
                dst=out/(stem+".json")
                if dst.exists():continue
                rel=np.linalg.solve(poses[i+gap,stream],poses[i,stream])
                jobs.append((base/dst.name,points/(stem+".npz"),aux/(stem+".npz"),dst,cfg,rel))
    if smoke:
        if jobs:solve(jobs[0])
        print(seq,"smoke",flush=True)
        return
    with ProcessPoolExecutor(4) as pool:
        for _ in pool.map(solve,jobs):pass
    assert len(list(out.glob("*_???_??.json")))==96
    (out/"complete").write_text("96\n")
    print(seq,96,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("sequence")
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    cv2.setNumThreads(1)
    run(a.sequence,a.smoke)
