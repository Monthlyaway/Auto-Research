"""Evaluate released RePoseD and DA3 relative poses on the physical rolling camera."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import poselib

from rsvi_gap_matches import digest, write_config
from rsvi_initialization import physical_rows
from rsvi_solve import CENTER_NS, TumRS, release, setup_view, truth_at, _load_mocap
from rsvi_two_frame import bearings, refine
from tum_reposed import RANSAC, BUNDLE, WHEEL_SHA, verify


def valid(model):
    return model is not None and np.isfinite(model).all() and np.linalg.norm(model[3]) > 1e-12


def solve_pair(job):
    info, cache, ids, camera, k, kd, distortion, truth, dest = job
    with np.load(cache) as z:
        assert list(z["ids"]) == ids
        xy, depth, direct = z["xy"], z["z"], z["direct"]
        info.update(da3_ms=float(z["da3_ms"]), sample_ms=float(z["sample_ms"]), match_ms=float(z["match_ms"]))
    assert xy.shape == (500,2,2) and depth.shape == (500,2) and direct.shape == (4,3)
    pixels = [np.ascontiguousarray(xy[:,i]) for i in (0,1)]
    x, y = [bearings((p-k[:2,2])/k.diagonal()[:2]) for p in pixels]
    times = physical_rows(x,y,kd,distortion)
    in_bounds = ((xy >= 0) & (xy < [camera["width"],camera["height"]])).all(axis=2)
    good = (in_bounds & np.isfinite(depth) & (depth > 0)).all(axis=1)
    info.update(depth_valid=int(good.sum()), original_matches=len(x), truth_available=truth is not None)
    starts = [("da3",direct,0.,{})]
    for shift, label in [(False,"reposed_scale"),(True,"reposed_shift")]:
        begin = perf_counter()
        model, stats = None, {}
        if good.sum() >= 3:
            estimate, raw = poselib.estimate_monodepth_relative_pose(
                pixels[0][good],pixels[1][good],depth[good,0].astype(float),depth[good,1].astype(float),
                camera,camera,dict(**RANSAC, monodepth_estimate_shift=shift),BUNDLE)
            values = [estimate.scale,estimate.shift1,estimate.shift2]
            finite = np.isfinite(values).all()
            stats = dict(inliers=int(raw["num_inliers"]),iterations=int(raw["iterations"]),
                         scale=float(values[0]) if finite else None,
                         shifts=list(map(float,values[1:])) if finite else None)
            if finite and estimate.scale > 0 and stats["inliers"] >= 3:
                model = np.vstack((estimate.pose.R,estimate.pose.t))
        starts.append((label,model,1000*(perf_counter()-begin),stats))
    rows = []
    for label, start, initial_ms, stats in starts:
        for kind in ("direct","pose_only","physical"):
            model, fit_ms = start, 0.
            if kind != "direct" and valid(start):
                tic = perf_counter()
                model, _ = refine(start,x,y,times if kind=="physical" else np.zeros_like(times),k)
                fit_ms = 1000*(perf_counter()-tic)
            ok = valid(model)
            angle = release.evaluate_R_t(truth[0],truth[1],model[:3],model[3]) if ok and truth is not None else (180.,180.)
            # Direct DA3 runs without correspondence extraction. RePoseD uses both
            # depth samples and matching. All refinements additionally use matches.
            pipeline_ms = info["da3_ms"]+initial_ms+fit_ms
            if label!="da3" or kind!="direct":
                pipeline_ms += info["match_ms"]
            if label!="da3":
                pipeline_ms += info["sample_ms"]
            rows.append(dict(**info, method=f"{label}_{kind}", valid=bool(ok), model=model.tolist() if ok else None,
                             rotation=angle[0], translation_axis=angle[1], initial_ms=initial_ms, fit_ms=fit_ms,
                             pipeline_ms=pipeline_ms, **stats))
    tmp = dest.with_suffix(".partial")
    tmp.write_text(json.dumps(rows,allow_nan=False)+"\n")
    tmp.replace(dest)


def run(a):
    seq = a.sequence
    view = a.output/"views/cam1"
    setup_view(a.data,view,"cam1",seq)
    mocap = _load_mocap(str(a.data/f"dataset-seq{seq}/mav0/mocap0/data.csv"))
    wheel = Path("artifacts/reposed-release/poselib-2.0.5-cp312-cp312-linux_x86_64.whl")
    assert digest(wheel) == WHEEL_SHA
    if a.smoke:
        verify()
    for gap in (10,20):
        tag = f"seq{seq}/cam1/stride{gap}"
        source, out = a.input/tag, a.output/tag
        out.mkdir(exist_ok=True,parents=True)
        cfg = json.loads((source/"config.json").read_text())
        assert int((source/"complete").read_text()) == 100
        ds = TumRS(str(view),sequences=[seq],strides=[gap],max_pairs=100)
        k, kd, dist = ds.K_undist, ds.K_dist, ds.dist
        for v, name in [(k,"k"),(kd,"kd"),(dist,"dist")]:
            np.testing.assert_array_equal(v,cfg[name])
        cam = dict(model="PINHOLE",width=ds.width,height=ds.height,
                   params=[k[0,0],k[1,1],k[0,2],k[1,2]])
        cfg_out = dict(extractor=cfg, wheel_sha=WHEEL_SHA, cpu_host=__import__("socket").gethostname(),
                       ransac=RANSAC, bundle=BUNDLE, workers=a.workers, code_sha=digest(Path(__file__)),
                       refinement_sha=digest(Path(refine.__code__.co_filename)))
        write_config(out/"config.json",cfg_out)
        jobs = []
        for i, ids in enumerate(cfg["matcher"]["pairs"][:1] if a.smoke else cfg["matcher"]["pairs"]):
            dst = out/f"{i:03d}.json"
            if dst.exists():
                continue
            assert ids == [ds.data[i]["id1"],ds.data[i]["id2"]]
            ts = [int(key.split("_")[1]) for key in ids]
            gt = truth_at(ts,mocap,ds.T_cam_imu,CENTER_NS)
            info = dict(sequence=seq,camera="cam1",stride=gap,pair=i,source_ns=ts[0],target_ns=ts[1],
                        depth_gpu=cfg["gpu"],match_gpu=cfg["matcher"]["gpu"])
            jobs.append((info,source/f"{i:03d}.npz",ids,cam,k,kd,dist,gt,dst))
        with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context("fork")) as pool:
            for n,_ in enumerate(pool.map(solve_pair,jobs),1):
                if n%25 == 0 or a.smoke:
                    print(tag,n,flush=True)
        if a.smoke:
            return
        assert len(list(out.glob("???.json"))) == 100
        (out/"complete").write_text("100\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--input",type=Path,default=Path("outputs/rsvi-da3"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-da3-solvers"))
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--workers",type=int,default=4)
    cv2.setNumThreads(1)
    run(p.parse_args())
