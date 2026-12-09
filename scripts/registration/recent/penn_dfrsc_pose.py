"""Fit released and uncertainty-weighted pose models on restored Penn observations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from openloris_office import digest, freeze
from penn_camera import CENTER, GAPS, SEQUENCES, SENSORS, SIZE, WH
from penn_precision_pose import affine_start, camera, row_gradient
from rsvi_covariance import fit
from rsvi_gap_cheirality import decompose
from rsvi_solve import release
from rsvi_two_frame import bearings

ROOT = Path("outputs/penn-dfrsc")
OUT = Path("outputs/penn-dfrsc-solvers")


def far_start(p, q, focal, seed):
    order = np.random.RandomState(seed+331).permutation(len(p))
    inv_k = np.linalg.inv(np.diag([focal,focal]))
    principal = np.array([[CENTER,CENTER]])
    x,y = [(inv_k @ (v[order]-principal).T).T for v in (p,q)]
    cv2.setRNGSeed(seed)
    e,mask = cv2.findEssentialMat(x,y,np.eye(3),method=cv2.RANSAC,threshold=1/focal,prob=.99999)
    return decompose(e,x,y,mask,1e9)[0]


def work(job):
    sensor,seq,i,gap = job
    tag = Path(sensor)/seq
    stem = f"{i:06d}_{gap:02d}"
    parent = Path("outputs/penn-matches")/tag/(stem+".npz")
    raw = json.loads((Path("outputs/penn-solvers")/tag/(stem+".json")).read_text())
    cam = camera(sensor)
    f = cam.focal
    with np.load(ROOT/tag/(stem+".npz")) as z, np.load(parent) as prev:
        assert str(z["parent_sha"]) == digest(parent)
        for k in ("frames","stamps","idx","seed"):
            np.testing.assert_array_equal(z[k],prev[k])
        frames,stamps = z["frames"].tolist(),z["stamps"].tolist()
        assert frames == [i,i+gap] == raw["frames"] and stamps == raw["stamps"]
        idx,seed = z["idx"],int(z["seed"])
        p,q = z["p"],z["q"]
        jac,cov = z["jac"],np.linalg.inv(z["precision"].astype(float))
        costs = {k:float(z[k]) for k in ("match_ms","affine_ms")}
        costs["restore_remap_ms"] = z["restore_remap_ms"].tolist()
        original = far_start(prev["p"],prev["q"],f,seed)
    ref, = [r for r in raw["rows"] if r["method"] == "far"]
    assert (original is not None) == ref["valid"]
    if original is not None:
        np.testing.assert_allclose(original,ref["model"],rtol=0,atol=1e-10)
    tic = perf_counter()
    restored = far_start(p,q,f,seed)
    init_ms = 1000*(perf_counter()-tic)
    pix = np.stack((p[idx],q[idx]),axis=1).astype(float)
    x,y = [bearings((v-CENTER)/f) for v in pix.transpose(1,0,2)]
    tau = (cam.project(pix)[...,1]+.5)/WH[1]-.5
    grad = row_gradient(cam,pix)
    ac = np.zeros((len(x),12))
    ac[:,:4] = np.column_stack((x[:,:2],y[:,:2]))
    ac[:,4:6] = (pix[...,1]+.5)/SIZE-.5
    ac[:,[6,9,7,10]] = jac.reshape(-1,4)
    rows = []
    def save(name,m,init,elapsed,**extra):
        rows.append(dict(method=name,model=m.tolist() if m is not None else None,
                         initial_ms=init,fit_ms=elapsed,**extra))
    save("restored_far",restored,init_ms,0.)
    tic = perf_counter()
    affine,n = affine_start(ac,f,f/SIZE,True)
    save("restored_affine_lm",affine,1000*(perf_counter()-tic),0.,inliers=n)
    for name,start,elapsed in (("restored",restored,init_ms),("raw_start_restored",original,ref["fit_ms"])):
        for mode in ("central","angular"):
            tic = perf_counter()
            m = fit(start,x,y,tau,grad,np.full(2,f),cov,mode)[0] if start is not None else None
            save(f"{name}_{mode}_cov",m,elapsed,1000*(perf_counter()-tic))
    freeze(OUT/tag/(stem+".json"),dict(frames=frames,stamps=stamps,rows=rows,**costs))


def run(a):
    tag=Path(a.sensor)/a.sequence
    root=ROOT/tag
    cell=OUT/tag
    cell.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((root/"config.json").read_text())
    assert int((root/"complete").read_text()) == 288
    freeze(cell/"config.json",dict(parent=cfg,code=digest(Path(__file__)),opencv=cv2.__version__,
           solver=digest(Path(release.pysuperansac.__file__)),fit=digest(Path(fit.__code__.co_filename))))
    jobs=[(a.sensor,a.sequence,i,g) for i in cfg["parent"]["selection"]["anchors"] for g in GAPS
          if not (cell/f"{i:06d}_{g:02d}.json").exists()]
    if a.smoke:
        if jobs:
            work(jobs[0])
        print(tag,"smoke",flush=True)
        return
    with ProcessPoolExecutor(5) as pool:
        for _ in pool.map(work,jobs):
            pass
    assert len(list(cell.glob("??????_??.json"))) == 288
    (cell/"complete").write_text("288\n")
    print(tag,288,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("sensor",choices=SENSORS)
    p.add_argument("sequence",choices=SEQUENCES)
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
