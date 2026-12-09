"""Estimate a readout-angle prior scale after removing central-pose directions."""
import argparse
import json
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
import pandas as pd

from openloris_office import digest, freeze
from rsvi_angular_modes import pose_at, residual
from rsvi_density import weighted_fit
from rsvi_synthetic_fit import K, error
from rsvi_two_frame import RATE_SCALE, bearings, refine, tangent_basis

GRID = np.r_[0.,np.geomspace(.0001,RATE_SCALE,32)]


def estimate_scale(central, x, y, rows, f):
    r = central[:3]
    t = central[3]/np.linalg.norm(central[3])
    tangent = tangent_basis(t)
    def values(v):
        rot, axis = pose_at(v,r,t,tangent)
        return residual(rot,axis,v[5:].reshape(2,3),x,y,rows,f).ravel()
    e = values(np.zeros(11))
    step = 1e-6
    jac = np.column_stack([(values(d)-values(-d))/(2*step) for d in step*np.eye(11)])
    sigma = max(.25,np.median(abs(e-np.median(e)))/.67449)
    wt = 1/np.sqrt(1+(e/sigma)**2)
    pose = wt[:,None]*jac[:,:5]
    candidates = np.column_stack([wt[:,None]*jac[:,5:], wt*e/sigma])
    projected = candidates - pose @ np.linalg.lstsq(pose,candidates,rcond=1e-10)[0]
    u, s, _ = np.linalg.svd(projected[:,:6],full_matrices=False)
    z = projected[:,6] @ u
    ratio = (np.outer(GRID,s)/sigma)**2
    cost = (np.log1p(ratio)-z**2*ratio/(1+ratio)).sum(axis=1)
    j = int(np.argmin(cost))
    return float(GRID[j]), dict(pixel_scale=float(sigma),objective=cost.tolist(),singular_values=s.tolist(),
                               standardized_evidence=z.tolist(),selected_index=j)


def solve_cell(job):
    path,record = job
    with path.open() as fp:
        n,m = map(int,fp.readline().split())
        truth = np.loadtxt(fp,max_rows=4).reshape(4,3)
        start = np.loadtxt(fp,max_rows=m).reshape(m,3)[:4] if m else None
        ac = np.loadtxt(fp)
    assert ac.shape == (n,12)
    np.testing.assert_allclose(error(start,truth),[record.R_err_deg,record.t_err_deg],atol=1e-5,rtol=1e-5)
    x,y = bearings(ac[:,:2]),bearings(ac[:,2:4])
    tau = ac[:,4:6]
    f = K.diagonal()[:2]
    pred = {"release_7ac": (start,0.)}
    stats = {}
    if start is not None:
        tic = perf_counter()
        center,_ = refine(start,x,y,np.zeros_like(tau),K)
        setup = 1000*(perf_counter()-tic)
        pred["central"] = center,setup
        tic = perf_counter()
        full,_ = refine(start,x,y,tau,K)
        pred["original_075"] = full,1000*(perf_counter()-tic)
        tic = perf_counter()
        scale,stats = estimate_scale(center,x,y,tau,f)
        select_ms = 1000*(perf_counter()-tic)
        stats.update(scale=scale,selection_ms=select_ms)
        for name,s in (("central_start_075",RATE_SCALE),("central_start_010",.01),("estimated",scale)):
            tic = perf_counter()
            if s == 0:
                model = center
            else:
                # Scalar multiplication of the entire loss leaves its minimizer unchanged.
                # This realizes the requested prior using the exact shared physical fitter.
                model,_,_ = weighted_fit(center,x,y,tau,f,np.full(n,(s/RATE_SCALE)**2))
            ms = 1000*(perf_counter()-tic)+setup+(select_ms if name=="estimated" else 0)
            pred[name] = model,ms
    rows = []
    for name in ("release_7ac","central","original_075","central_start_075","central_start_010","estimated"):
        model,ms = pred.get(name,(None,0.))
        r,t = error(model,truth)
        rows.append(dict(method=name,rotation=r,translation_axis=t,valid=model is not None,model=None if model is None else model.tolist(),refine_ms=ms))
    return dict(scene_sha=digest(path),trial=int(record.trial),readout=record.param_value,solver_ms=record.time_ms,
                selected=stats,rows=rows)


def run(a):
    out=a.root/"scale-fit"
    out.mkdir(parents=True,exist_ok=True)
    freeze(out/"config.json",dict(grid=GRID.tolist(),source=digest(Path(__file__)),
                                 residual=digest(Path(residual.__code__.co_filename)),prior_solver=digest(Path(weighted_fit.__code__.co_filename)),
                                 reference=digest(Path(refine.__code__.co_filename)),release=Path("artifacts/rsvi-synthetic/manifest.sha256").read_text()))
    # Use serial calls for the one-scene process check and keep the same outputs.
    for trial in range(50,150):
        csvfile=a.root/"ac_rs_7direct"/f"{trial}.csv"
        while not csvfile.is_file(): sleep(5)
        d=pd.read_csv(csvfile).query("experiment=='increasing_rs'")
        assert len(d)==6 and set(d.trial)=={trial}
        for row in d.itertuples():
            dst=out/f"{trial}_{row.param_value:.2f}.json"
            if not dst.exists():
                src=a.root/"scenes/increasing_rs"/f"{row.param_value:.6f}-{trial}.txt"
                result=solve_cell((src,row))
                tmp=dst.with_suffix(".partial")
                tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
                tmp.replace(dst)
            if a.smoke: return
        if trial%10==0: print("seed",12345+trial,flush=True)
    assert len(list(out.glob("*_*.json")))==600
    (out/"complete").write_text("600\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs/rsvi-synthetic-scale"))
    p.add_argument("--smoke",action="store_true")
    run(p.parse_args())
