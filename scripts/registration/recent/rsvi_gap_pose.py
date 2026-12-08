"""Fit identical native RoMa v2 pose trials across five physical frame separations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from rsvi_constant_rate import estimate as constant_rate
from rsvi_gap_matches import GAPS, RoMaV2, digest, write_config
from rsvi_initialization import physical_rows
from rsvi_solve import CENTER_NS, release, truth_at, _load_mocap
from rsvi_two_frame import READOUT, bearings, refine
from romav2.geometry import estimate_pose_cv2_ransac


def refinements(start, x, y, times, k, ratio):
    for label in ("pose_only", "constant_rate", "physical"):
        begin = perf_counter()
        model = None
        if start is not None:
            if label == "constant_rate":
                model, _ = constant_rate(start, x, y, ratio, k.diagonal()[:2], False, None)
            else:
                rows = times if label == "physical" else np.zeros_like(times)
                model, _ = refine(start, x, y, rows, k)
        yield label, model, 1000*(perf_counter()-begin)


def solve_pair(job):
    seq, index, pair, cfg, source, dest, gt = job
    k = np.asarray(cfg["k"])
    width, height = cfg["size"]
    focal = k.diagonal()[:2]
    ts = [pair["source_ns"], pair["target_ns"]]
    with np.load(source) as data:
        np.testing.assert_array_equal(data["stamps"], ts)
        points = torch.from_numpy(data["points"])
        assert points.shape == (5000, 4)
        seed = int(data["seed"])
        match_ms = float(data["match_ms"])

    scale = 480/min(width, height)
    k480 = k.copy()
    k480[:2] *= scale
    p, q = RoMaV2.to_pixel_coordinates(points, height*scale, width*scale, height*scale, width*scale)
    p, q = p.numpy()-.5, q.numpy()-.5
    threshold = .5/(2*np.mean(np.abs(k480[:2,:2])))
    x, y = [bearings((v-k480[:2,2])/k480.diagonal()[:2]) for v in (p,q)]
    # Check the very same rays against the native-coordinate inverse mapping.
    np.testing.assert_allclose(x[:,:2]*focal+k[:2,2], p/scale, rtol=1e-6, atol=1e-4)
    tau = physical_rows(x,y,np.asarray(cfg["k_dist"]),np.asarray(cfg["distortion"]))
    dt = (ts[1]-ts[0])*1e-9
    ratio = 1+(READOUT/dt)*(tau[:,1]-tau[:,0])
    subset = np.sort(np.random.default_rng(seed+557).choice(len(x),500,replace=False))
    order = np.arange(len(x))
    rng = np.random.default_rng(seed+331)
    results = []
    for trial in range(5):
        order = order[rng.permutation(len(x))]
        cv2.setRNGSeed(seed+trial)
        begin = perf_counter()
        inliers, start, failure = 0, None, ""
        try:
            r, t, mask = estimate_pose_cv2_ransac(p[order], q[order], k480, k480, threshold, conf=.99999)
            model = np.vstack((r, t.reshape(1,3)))
            if np.isfinite(model).all() and np.linalg.norm(model[3])>1e-12:
                start = model
                inliers = int(mask.sum())
            else:
                failure = "invalid pose"
        except (cv2.error, AssertionError) as error:
            failure = type(error).__name__
        initial_ms = 1000*(perf_counter()-begin)
        fits = [("native_5pt", start, 0., 5000)]
        for ids in ([slice(None),subset] if trial==0 else [slice(None)]):
            variants = refinements(start, x[ids], y[ids], tau[ids], k, ratio[ids])
            fits.extend((label,m,ms,len(x[ids])) for label,m,ms in variants)
        for label, fitted, ms, count in fits:
            valid = fitted is not None and np.isfinite(fitted).all() and np.linalg.norm(fitted[3])>1e-12
            angles = (180.,180.)
            if valid and gt is not None:
                angles = release.evaluate_R_t(gt[0],gt[1],fitted[:3],fitted[3])
            results.append(dict(sequence=seq,pair=index,**pair,trial=trial,method=label,budget=count,
                            rotation=angles[0],translation_axis=angles[1],truth_available=gt is not None,
                            valid=bool(valid), model=fitted.tolist() if valid else None, inliers=inliers,
                            initializer_failure=failure,baseline_m=gt[2] if gt is not None else None,
                            match_ms=match_ms,initial_ms=initial_ms,fit_ms=ms,interval_s=dt))
    assert len(results)==23
    tmp = dest.with_suffix(".partial")
    tmp.write_text(json.dumps(results,allow_nan=False)+"\n")
    tmp.replace(dest)


def run(a):
    seq = a.sequence
    source = a.input/f"seq{seq}"
    dest = a.output/f"seq{seq}"
    dest.mkdir(parents=True,exist_ok=True)
    cfg = json.loads((source/"match-config.json").read_text())
    manifest = json.loads((source/"selection.json").read_text())
    assert cfg["selection_sha"] == digest(source/"selection.json")
    poses = a.data/f"dataset-seq{seq}/mav0/mocap0/data.csv"
    assert digest(poses) == manifest["mocap"]
    mocap = _load_mocap(str(poses))
    pairs = manifest["pairs"]
    assert len(pairs)==320 and all([p["gap"] for p in pairs[i:i+5]]==list(GAPS) for i in range(0,320,5))
    write_config(dest/"config.json", dict(matcher=cfg, selection=manifest, trials=5, scaled_short_side=480,
        source_sha=digest(Path(__file__)), official_fivepoint_sha=digest(Path(estimate_pose_cv2_ransac.__code__.co_filename)),
        endpoint_fit_sha=digest(Path(refine.__code__.co_filename)), constant_rate_sha=digest(Path(constant_rate.__code__.co_filename)),
        opencv=cv2.__version__, workers=a.workers, coordinate_offset=-.5, sensor_center_ns=CENTER_NS))
    jobs = []
    for i, pair in enumerate(pairs[:1] if a.smoke else pairs):
        target = dest/f"{i:03d}.json"
        if target.exists():
            continue
        stamps = [pair[k] for k in ("source_ns","target_ns")]
        gt = truth_at(stamps,mocap,np.asarray(cfg["camera_from_body"]),CENTER_NS)
        jobs.append((seq,i,pair,cfg,source/f"{i:03d}.npz",target,gt))
    with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context("fork")) as pool:
        for n, _ in enumerate(pool.map(solve_pair,jobs),1):
            if n%16==0 or a.smoke: print(seq,n,flush=True)
    if not a.smoke:
        assert len(list(dest.glob("???.json")))==320
        (dest/"complete").write_text("320\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--input",type=Path,default=Path("outputs/rsvi-native-gaps"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-native-gap-solvers"))
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    run(p.parse_args())
