"""Separate spatial coverage and effective weight in dense rolling-shutter pose fitting."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import least_squares
import torch

from rsvi_angular_modes import pose_at, residual
from rsvi_gap_matches import RoMaV2, digest, write_config
from rsvi_initialization import physical_rows
from rsvi_solve import CENTER_NS, release, truth_at, _load_mocap
from rsvi_two_frame import RATE_SCALE, SCALES, bearings, refine, robust_residual, tangent_basis


def weighted_fit(start, x, y, rows, focal, weights):
    t0 = start[3]/np.linalg.norm(start[3])
    basis = tangent_basis(t0)
    sqrt_weight = np.sqrt(weights)

    def cost(p, scale):
        r,t = pose_at(p,start[:3],t0,basis)
        e = residual(r,t,p[5:].reshape(2,3),x,y,rows,focal)
        return np.r_[sqrt_weight*robust_residual(e,scale),p[5:]/RATE_SCALE]

    p = np.zeros(11)
    bounds = np.r_[np.full(5,np.inf), np.full(6,.3)]
    for scale in SCALES:
        fit = least_squares(cost,p,args=(scale,),bounds=(-bounds,bounds),max_nfev=30,
                            xtol=1e-6,ftol=1e-6,gtol=1e-6)
        p = fit.x
    r,t = pose_at(p,start[:3],t0,basis)
    return np.vstack((r,t)),p[5:].reshape(2,3),float(np.sum(fit.fun**2))


def check_duplicate():
    rng = np.random.default_rng(521)
    x,y = [bearings(rng.normal(0,.28,(48,2))) for _ in range(2)]
    tau = rng.uniform(-.45,.45,(48,2))
    pose = np.vstack((np.eye(3),[1.,0.,0.]))
    focal = np.array([600.,620.])
    axes = np.array([[.03,.04,-.02],[-.04,.015,.006]])
    signed = residual(pose[:3],pose[3],axes,x,y,tau,focal)
    cost = np.sum(robust_residual(signed,1.)**2)+np.sum((axes/RATE_SCALE)**2)
    tiled = np.tile(signed,(10,1))
    repeated = np.sum(.1*robust_residual(tiled,1.)**2)+np.sum((axes/RATE_SCALE)**2)
    np.testing.assert_allclose(repeated,cost,rtol=1e-13)
    # A consistent scene with row-dependent rays also tests the actual fitted pose.
    from scipy.spatial.transform import Rotation
    r = Rotation.from_rotvec([.02,.08,-.03])
    xyz = x*rng.uniform(2.,9.,(len(x),1))
    dest = r.apply(xyz)+pose[3]
    clean = [Rotation.from_rotvec(tau[:,j,None]*axes[j]).apply(z) for j,z in enumerate((xyz,dest))]
    obs = [z/z[:,2:] for z in clean]
    a,_,obj = weighted_fit(pose,*obs,tau,focal,np.ones(len(x)))
    b,_,obj2 = weighted_fit(pose,*(np.tile(z,(10,1)) for z in obs),
                            np.tile(tau,(10,1)),focal,np.full(10*len(x),.1))
    raw,diag = refine(pose,*obs,tau,np.diag([*focal,1.]))
    np.testing.assert_allclose(a,b,atol=1e-6)
    np.testing.assert_allclose(a,raw,atol=1e-6)
    np.testing.assert_allclose([obj,obj2],[diag["final"]]*2,rtol=1e-8,atol=1e-9)
    return dict(objective_duplicate_abs=abs(repeated-cost),pose_duplicate_max=float(np.max(abs(a-b))),
                pose_reference_max=float(np.max(abs(raw-a))),fit_objective_duplicate_abs=abs(obj-obj2))


def compare(job):
    seq,i,pair,cfg,point_file,native_file,far_file,dst,gt = job
    with np.load(point_file) as points:
        np.testing.assert_array_equal(points["stamps"],[pair["source_ns"],pair["target_ns"]])
        xy = torch.from_numpy(points["points"])
        seed = int(points["seed"])
    native,far = [json.loads(path.read_text()) for path in (native_file,far_file)]
    for trialset in (native,far):
        assert len(trialset)==23 and all(row["sequence"]==seq and row["pair"]==i and
            row["source_ns"]==pair["source_ns"] and row["target_ns"]==pair["target_ns"] for row in trialset)
    native0, far0 = [next(v for v in rr if v["trial"]==0 and v["method"]=="native_5pt") for rr in (native,far)]
    parents = [dict(v,method=f"native_physical_{v['budget']}",effective=v["budget"]) for v in native
               if v["trial"]==0 and v["method"]=="physical"]
    parents.append(dict(native0,method="native_5pt",effective=None))
    parents.append(dict(far0,method="far_5pt",effective=None))
    parents.append(dict(next(v for v in far if v["trial"]==0 and v["method"]=="physical" and v["budget"]==5000),
                        method="far_physical_5000",effective=5000))
    w,h = cfg["size"]
    scale = 480/min(w,h)
    k = np.asarray(cfg["k"])
    k480 = k.copy()
    k480[:2] *= scale
    p,q = [v.numpy()-.5 for v in RoMaV2.to_pixel_coordinates(xy,h*scale,w*scale,h*scale,w*scale)]
    x,y = [bearings((v-k480[:2,2])/k480.diagonal()[:2]) for v in (p,q)]
    tau = physical_rows(x,y,np.asarray(cfg["k_dist"]),np.asarray(cfg["distortion"]))
    subset = np.sort(np.random.default_rng(seed+557).choice(len(x),500,replace=False))
    grid = np.clip(np.floor(8*p/[w*scale,h*scale]).astype(int),0,7)
    _,cell,freq = np.unique(grid[:,0]+8*grid[:,1],return_inverse=True,return_counts=True)
    uniform = np.full(len(x),500./len(x))
    spatial = 500./(len(freq)*freq[cell])
    variants = [
        ("effective500",native0,slice(None),uniform),
        ("grid_effective500",native0,slice(None),spatial),
        ("subset_effective5000",native0,subset,np.full(500,10.)),
        ("far_effective500",far0,slice(None),uniform),
    ]
    if i==0:
        variants.append(("reference_replay",native0,slice(None),np.ones(len(x))))
    for label,base,ids,weight in variants:
        tic = perf_counter()
        model, omega, objective = None,None,None
        if base["valid"]:
            model, omega, objective = weighted_fit(np.asarray(base["model"]),x[ids],y[ids],tau[ids],k.diagonal()[:2],weight)
        elapsed = 1000*(perf_counter()-tic)
        ok = model is not None and np.isfinite(model).all()
        angle = release.evaluate_R_t(gt[0],gt[1],model[:3],model[3]) if ok and gt is not None else (180.,180.)
        replay_difference = None
        if label=="reference_replay" and ok:
            other = next(v for v in parents if v["method"]=="native_physical_5000")
            replay_difference = float(np.max(np.abs(model-np.asarray(other["model"]))))
        parents.append(dict(base, method=label, budget=len(weight), effective=float(weight.sum()),
                        rotation=angle[0],translation_axis=angle[1],valid=bool(ok),fit_ms=elapsed,
                        occupied_cells=len(freq),replay_model_max=replay_difference,
                        model=model.tolist() if ok else None, omega=omega.tolist() if ok else None,
                        objective=objective))
    tmp = dst.with_suffix(".partial")
    tmp.write_text(json.dumps(parents,allow_nan=False)+"\n")
    tmp.replace(dst)


def run(a):
    seq = a.sequence
    native,far,points,out = [root/f"seq{seq}" for root in (a.native,a.far,a.input,a.output)]
    assert (far/"complete").read_text().strip()=="320"
    cfg = json.loads((native/"config.json").read_text())
    assert json.loads((far/"config.json").read_text())["native_parent_sha"]==digest(native/"config.json")
    out.mkdir(parents=True,exist_ok=True)
    tests = check_duplicate()
    write_config(out/"config.json",dict(native=cfg,native_sha=digest(native/"config.json"),far_sha=digest(far/"config.json"),
                code_sha=digest(Path(__file__)),weights_per_pair=[500,5000],grid=[8,8],duplicate_test=tests,workers=a.workers))
    path = a.data/f"dataset-seq{seq}/mav0/mocap0/data.csv"
    assert digest(path)==cfg["selection"]["mocap"]
    mocap = _load_mocap(str(path))
    jobs = []
    pairs = cfg["selection"]["pairs"]
    for i,pair in enumerate(pairs[:1] if a.smoke else pairs):
        dst = out/f"{i:03d}.json"
        if dst.exists():continue
        gt = truth_at([pair["source_ns"],pair["target_ns"]],mocap,np.asarray(cfg["matcher"]["camera_from_body"]),CENTER_NS)
        jobs.append((seq,i,pair,cfg["matcher"],points/f"{i:03d}.npz",native/dst.name,far/dst.name,dst,gt))
    with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context("fork")) as pool:
        for n,_ in enumerate(pool.map(compare,jobs),1):
            if a.smoke or n%32==0: print(seq,n,flush=True)
    if not a.smoke:
        assert len(list(out.glob("???.json")))==320
        (out/"complete").write_text("320\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--input",type=Path,default=Path("outputs/rsvi-native-gaps"))
    p.add_argument("--native",type=Path,default=Path("outputs/rsvi-native-gap-solvers"))
    p.add_argument("--far",type=Path,default=Path("outputs/rsvi-far-gap-solvers"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-density"))
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    run(p.parse_args())
