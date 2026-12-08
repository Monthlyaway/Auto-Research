"""Infer normalized transverse readout motion from two-image epipolar residuals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import cv2
import h5py
import numpy as np
from scipy.optimize import least_squares

from rsvi_angular_modes import pose_at, residual
from rsvi_gap_matches import digest, write_config
from rsvi_initialization import physical_rows
from rsvi_solve import CENTER_NS, TumRS, release, setup_view, truth_at, _load_mocap
from rsvi_translation_oracle import shutter_displacements
from rsvi_two_frame import READOUT, RATE_SCALE, SCALES, bearings, robust_residual, tangent_basis


def transport(old_axis, basis, axis):
    # Shortest-arc transport on the sphere. The local pose chart stays in the
    # hemisphere around old_axis, so the antipodal singularity is unreachable.
    return basis - np.outer(old_axis+axis, axis@basis)/(1+old_axis@axis)


def estimate(start, x, y, tau, travel, focal, ratio, prior):
    r0 = start[:3]
    t0 = start[3]/np.linalg.norm(start[3])
    basis = tangent_basis(t0)

    def unpack(p):
        r, t = pose_at(p,r0,t0,basis)
        frame = transport(t0,basis,t)
        movement = ratio * (p[11:].reshape(2,2) @ frame.T)
        return r, t, p[5:11].reshape(2,3), movement

    def cost(p, scale):
        r, t, angular, move = unpack(p)
        baseline = t + travel[:,:1]*move[0] - travel[:,1:]*move[1]
        pixels = residual(r,baseline,angular,x,y,tau,focal)
        return np.r_[robust_residual(pixels,scale),p[5:11]/RATE_SCALE,p[11:]/prior]

    p = np.zeros(15)
    lo = np.r_[np.full(5,-np.inf), np.full(6,-.3),np.full(4,-np.inf)]
    direct = residual(r0,t0,np.zeros((2,3)),x,y,tau,focal)
    exact = robust_residual(direct,SCALES[0])
    np.testing.assert_allclose(cost(p,SCALES[0])[:len(x)],exact,atol=1e-10,rtol=1e-9)
    calls = 0
    for scale in SCALES:
        result = least_squares(cost,p,args=(scale,),bounds=(lo,-lo),max_nfev=30,xtol=1e-6,ftol=1e-6,gtol=1e-6)
        p = result.x
        calls += result.nfev
    r,t,angular,move = unpack(p)
    chart = transport(t0,basis,t)
    np.testing.assert_allclose(chart.T@chart,np.eye(2),atol=1e-10)
    np.testing.assert_allclose(t@chart,0.,atol=1e-10)
    return np.vstack((r,t)),angular,move,calls,int(result.status)


def fit(job):
    info, ac, intrinsics, start, parent, truth, true_velocity, dst = job
    k,kd,dist = intrinsics
    focal = k.diagonal()[:2]
    x,y = bearings(ac[:,:2]),bearings(ac[:,2:4])
    tau = physical_rows(x,y,kd,dist)
    rng = np.random.default_rng(811+info["pair"])
    shuffled = np.column_stack([tau[rng.permutation(len(tau)),j] for j in range(2)])
    ratio = READOUT/((info["target_ns"]-info["source_ns"])*1e-9)
    values = []
    for name, rows, prior in [("transverse",tau,1.),("half_prior",tau,.5),("shuffled",shuffled,1.)]:
        begin = perf_counter()
        model, extras = None, {}
        if start is not None:
            model, w, u, calls, status = estimate(start,x,y,tau,rows,focal,ratio,prior)
            extras = dict(omega=w.tolist(),displacement=u.tolist(),evaluations=calls,status=status)
        elapsed = 1000*(perf_counter()-begin)
        valid = model is not None and np.isfinite(model).all()
        angles = (180.,180.)
        if valid and truth is not None:
            angles = release.evaluate_R_t(truth[0],truth[1],model[:3],model[3])
            if true_velocity is not None:
                t = truth[1]
                expected = np.stack([truth[0]@true_velocity[0],true_velocity[1]])
                expected -= (expected@t)[:,None]*t
                # Both pose axes and their readout vectors share a global sign.
                estimated = (1 if model[3]@t >= 0 else -1)*u
                norms = np.linalg.norm(expected,axis=1)
                den = norms*np.linalg.norm(estimated,axis=1)
                dots = np.sum(estimated*expected,axis=1)
                extras.update(true_norm=norms.tolist(),estimated_norm=np.linalg.norm(estimated,axis=1).tolist(),
                              cosine=[float(v/d) if d>1e-12 else None for v,d in zip(dots,den,strict=True)],
                              displacement_error=np.linalg.norm(estimated-expected,axis=1).tolist())
        values.append(dict(**info,method=name,truth_available=truth is not None,valid=bool(valid),ms=elapsed,
                    rotation=angles[0],translation_axis=angles[1],model=model.tolist() if valid else None,
                    normalized_readout=ratio,**extras))
    tmp = dst.with_suffix(".partial")
    tmp.write_text(json.dumps([parent,*values],allow_nan=False)+"\n")
    tmp.replace(dst)


def run(a):
    src = Path("data/tum-rsvi")
    seq = a.sequence
    view = a.output/"views/cam1"
    setup_view(src,view,"cam1",seq)
    mocap = _load_mocap(str(src/f"dataset-seq{seq}/mav0/mocap0/data.csv"))
    for gap in (10,20):
        tag = f"seq{seq}/cam1/stride{gap}"
        ds = TumRS(str(view),sequences=[seq],strides=[gap],max_pairs=100)
        folder = a.output/tag
        folder.mkdir(parents=True,exist_ok=True)
        parent_cfg = json.loads((a.parent/tag/"config.json").read_text())
        with h5py.File(a.cache/tag/"acs.h5") as h:
            cfg = json.loads(h.attrs["config"])
            assert h.attrs["complete"] and cfg==parent_cfg["extractor"]
            pairs = cfg["pairs"]
            assert len(pairs)==100
            write_config(folder/"config.json",dict(parent=parent_cfg,source_sha=digest(Path(__file__)),workers=a.workers,
                        displacement_prior="readout/interframe",scales=list(SCALES),omega_prior=RATE_SCALE,
                        residual_sha=digest(Path(residual.__code__.co_filename))))
            jobs = []
            for i,ids in enumerate(pairs[:1] if a.smoke else pairs):
                dst = folder/f"{i:03d}.json"
                if dst.exists():
                    continue
                ac = h["acs"][str(i)]
                parent = next(v for v in json.loads((a.parent/tag/f"{i:03d}.json").read_text()) if v["method"]=="physical")
                base = json.loads((a.solvers/tag/"MSAC"/f"{i:03d}-ac_rs_7direct.json").read_text())
                ts = [parent[k] for k in ("source_ns","target_ns")]
                assert ids==[ac.attrs["id1"],ac.attrs["id2"]]==[f"seq{seq}_{t}" for t in ts]
                assert ts==[base[k] for k in ("source_ns","target_ns")]
                info = {k:parent[k] for k in ("sequence","camera","stride","pair","source_ns","target_ns","initial_solver_ms","match_ms","match_gpu","n_acs")}
                gt = truth_at(ts,mocap,ds.T_cam_imu,CENTER_NS)
                v = shutter_displacements(ts,mocap,ds.T_cam_imu,gt[2]) if gt is not None else None
                start = np.array(base["model"])[:4] if base["valid"] else None
                jobs.append((info,ac[:],(ds.K_undist,ds.K_dist,ds.dist),start,parent,gt,v,dst))
        with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context("fork")) as pool:
            for n,_ in enumerate(pool.map(fit,jobs),1):
                if n%25==0 or a.smoke: print(tag,n,flush=True)
        if a.smoke:return


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    for name in ("cache","solvers","output","parent"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
