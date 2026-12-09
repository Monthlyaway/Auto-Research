"""Replay released five-point poses and explicitly select OpenCV's far-point overload."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from rsvi_gap_matches import RoMaV2, digest, write_config
from rsvi_gap_pose import refinements
from rsvi_initialization import physical_rows
from rsvi_solve import CENTER_NS, release, truth_at, _load_mocap
from rsvi_two_frame import READOUT, bearings


def decompose(essential, p, q, mask, distance):
    best, count = None, 0
    counts = []
    if essential is not None:
        for candidate in np.split(essential,len(essential)//3):
            n,r,t,_,_ = cv2.recoverPose(candidate,p,q,np.eye(3),distanceThresh=distance,mask=mask.copy())
            counts.append(int(n))
            if n > count:
                best, count = np.vstack((r,t.reshape(1,3))), int(n)
    return best, count, counts


def verify_overload():
    rng = np.random.default_rng(23)
    xyz = rng.uniform([-.6,-.5,1],[.6,.5,1.2],(300,3))
    rot = cv2.Rodrigues(np.array([.01,.03,-.04]))[0]
    cases = []
    for step in (.003,.1):
        t = np.array([step,0.,0.])
        p = xyz[:,:2]/xyz[:,2:]
        q = xyz@rot.T+t
        q = q[:,:2]/q[:,2:]
        e = np.cross(t,np.eye(3)).T@rot
        mask = np.ones((len(p),1),np.uint8)
        native = cv2.recoverPose(e,p,q,np.eye(3),1e9,mask=mask.copy())
        near, n50, _ = decompose(e,p,q,mask,50.)
        far, nfar, _ = decompose(e,p,q,mask,1e9)
        assert len(native) == 4 and native[0] == n50 == (0 if step==.003 else len(xyz))
        assert nfar == len(xyz)
        np.testing.assert_allclose(far[:3],rot,atol=1e-12)
        np.testing.assert_allclose(far[3],t/step,atol=1e-12)
        if near is not None:
            np.testing.assert_allclose(near,far,atol=1e-12)
        cases.append(dict(baseline=step,points=len(p),positional=native[0],explicit50=n50,explicit_far=nfar))
    return cases


def solve(job):
    seq, i, pair, cfg, source, ref_file, dest, gt = job
    with np.load(source) as cache:
        np.testing.assert_array_equal(cache["stamps"],[pair["source_ns"],pair["target_ns"]])
        xy = torch.from_numpy(cache["points"])
        seed, match_ms = int(cache["seed"]), float(cache["match_ms"])
    w,h = cfg["size"]
    scale = 480/min(w,h)
    k = np.asarray(cfg["k"])
    k480 = k.copy()
    k480[:2] *= scale
    uv = RoMaV2.to_pixel_coordinates(xy,h*scale,w*scale,h*scale,w*scale)
    # Match the matrix products of the release precisely for the E replay.
    p,q = [(np.linalg.inv(k480[:2,:2])@(v.numpy()-.5-k480[None,:2,2]).T).T for v in uv]
    x,y = [bearings((v.numpy()-.5-k480[:2,2])/k480.diagonal()[:2]) for v in uv]
    tau = physical_rows(x,y,np.asarray(cfg["k_dist"]),np.asarray(cfg["distortion"]))
    dt = (pair["target_ns"]-pair["source_ns"])*1e-9
    ratio = 1 + READOUT/dt*(tau[:,1]-tau[:,0])
    subset = np.sort(np.random.default_rng(seed+557).choice(len(x),500,replace=False))
    order, rng = np.arange(len(x)), np.random.default_rng(seed+331)
    threshold = .5/(2*np.mean(np.abs(k480[:2,:2])))
    archived = json.loads(ref_file.read_text())
    lookup = {(r["trial"],r["budget"],r["method"]):r for r in archived}
    assert len(lookup)==23 and all((r["source_ns"],r["target_ns"])==(pair["source_ns"],pair["target_ns"]) for r in archived)
    rows, diagnostics = [], []
    for trial in range(5):
        order = order[rng.permutation(len(x))]
        pp,qq = p[order],q[order]
        cv2.setRNGSeed(seed+trial)
        then = perf_counter()
        e,mask = cv2.findEssentialMat(pp,qq,np.eye(3),threshold=threshold,prob=.99999)
        start, count, far = decompose(e,pp,qq,mask,1e9)
        initial_ms = 1000*(perf_counter()-then)
        native, n50, near = decompose(e,pp,qq,mask,50.)
        replay = lookup[trial,5000,"native_5pt"]
        assert (native is not None)==replay["valid"] and n50==replay["inliers"]
        if native is not None:
            np.testing.assert_allclose(native,replay["model"],atol=1e-9,rtol=1e-9)
        same = (native is None and start is None) or (
            native is not None and start is not None and np.array_equal(native,start))
        diagnostics.append(dict(sequence=seq,pair=i,**pair,trial=trial,essential=e.tolist() if e is not None else None,
            baseline_m=gt[2] if gt is not None else None,truth_available=gt is not None,
            ransac_inliers=int(np.count_nonzero(mask)),native_count=n50,far_count=count,
            native_candidates=near,far_candidates=far,identical_start=same))
        for budget, ids in [(5000,slice(None)),*([(500,subset)] if trial==0 else [])]:
            base = lookup[trial,budget,"pose_only"]
            opts = []
            if budget==5000:
                opts.append(("native_5pt",start,0.,False))
            if same:
                for label in ("pose_only","constant_rate","physical"):
                    old = lookup[trial,budget,label]
                    opts.append((label,np.asarray(old["model"]) if old["valid"] else None,old["fit_ms"],True))
            else:
                opts.extend((label,m,ms,False) for label,m,ms in
                            refinements(start,x[ids],y[ids],tau[ids],k,ratio[ids]))
            for label,m,ms,reused in opts:
                valid = m is not None and np.isfinite(m).all() and np.linalg.norm(m[3])>1e-12
                angles = release.evaluate_R_t(gt[0],gt[1],m[:3],m[3]) if valid and gt is not None else (180.,180.)
                rows.append(dict(base,method=label,valid=bool(valid),model=m.tolist() if valid else None,
                                 rotation=angles[0],translation_axis=angles[1],inliers=count,
                                 initializer_failure="" if start is not None else "no positive-depth solution",
                                 match_ms=match_ms,initial_ms=initial_ms,fit_ms=ms,reused_fit=reused))
    assert len(rows)==23
    for name, content in [(dest.with_suffix(".cheirality.json"),diagnostics),(dest,rows)]:
        tmp = name.with_suffix(".partial")
        tmp.write_text(json.dumps(content,allow_nan=False)+"\n")
        tmp.replace(name)


def run(a):
    seq = a.sequence
    source, parent, out = (root/f"seq{seq}" for root in (a.input,a.parent,a.output))
    cfg = json.loads((parent/"config.json").read_text())
    assert (parent/"complete").read_text().strip()=="320"
    assert cfg["matcher"] == json.loads((source/"match-config.json").read_text())
    out.mkdir(parents=True,exist_ok=True)
    write_config(out/"config.json",dict(**cfg,cheirality_sha=digest(Path(__file__)),
        cheirality_workers=a.workers, explicit_distance=1e9, native_replay_distance=50.,
        opencv_smoke=verify_overload(),native_parent_sha=digest(parent/"config.json")))
    path = a.data/f"dataset-seq{seq}/mav0/mocap0/data.csv"
    assert digest(path)==cfg["selection"]["mocap"]
    mocap = _load_mocap(str(path))
    poses = np.asarray(cfg["matcher"]["camera_from_body"])
    jobs = []
    pairs = cfg["selection"]["pairs"]
    for i,pair in enumerate(pairs[:1] if a.smoke else pairs):
        dst = out/f"{i:03d}.json"
        if dst.exists():
            continue
        gt = truth_at([pair["source_ns"],pair["target_ns"]],mocap,poses,CENTER_NS)
        jobs.append((seq,i,pair,cfg["matcher"],source/f"{i:03d}.npz",parent/dst.name,dst,gt))
    with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context("fork")) as pool:
        for n,_ in enumerate(pool.map(solve,jobs),1):
            if n%32==0 or a.smoke:
                print(seq,n,flush=True)
    if not a.smoke:
        assert len(list(out.glob("???.json")))==len(list(out.glob("???.cheirality.json")))==320
        (out/"complete").write_text("320\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--input",type=Path,default=Path("outputs/rsvi-native-gaps"))
    p.add_argument("--parent",type=Path,default=Path("outputs/rsvi-native-gap-solvers"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-far-gap-solvers"))
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    run(p.parse_args())
