"""Fit the monocular SOFT2-RS motion equation on archived TUM-RSVI correspondences."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import cv2
import h5py
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from rsvi_angular_modes import pose_at
from rsvi_initialization import physical_rows
from rsvi_solve import CENTER_NS, TumRS, release, setup_view, truth_at, _load_mocap
from rsvi_two_frame import READOUT, SCALES, bearings, robust_residual, tangent_basis

VARIANTS = ("uniform_symmetric", "rate_symmetric", "uniform_cauchy", "rate_cauchy")


def scaled_rotation(rotation, factors):
    vector = Rotation.from_matrix(rotation).as_rotvec()
    return Rotation.from_rotvec(factors[:, None] * vector)


def line_distances(model, x, y, factors, focal):
    rotation = scaled_rotation(model[:3], factors)
    target_line = np.cross(model[3], rotation.apply(x))
    source_line = rotation.apply(np.cross(y, model[3]), inverse=True)
    incidence = np.sum(y * target_line, axis=1)
    norms = np.column_stack([np.linalg.norm(line[:, :2] / focal, axis=1)
                             for line in (source_line, target_line)])
    sampson = incidence / np.maximum(np.linalg.norm(norms, axis=1), 1e-12)
    symmetric = incidence[:, None] / np.maximum(norms, 1e-12)
    return sampson, symmetric


def check_times(rotation, tau, fraction):
    vector = Rotation.from_matrix(rotation).as_rotvec()
    a = Rotation.from_rotvec((-fraction * tau[:, :1]) * vector)
    b = Rotation.from_rotvec((fraction * tau[:, 1:]) * vector)
    expected = (b * Rotation.from_matrix(rotation) * a).as_matrix()
    ratio = 1 + fraction * (tau[:, 1] - tau[:, 0])
    direct = scaled_rotation(rotation, ratio).as_matrix()
    err = float(np.max(np.abs(direct - expected)))
    np.testing.assert_allclose(err, 0, atol=1e-10)
    np.testing.assert_allclose(scaled_rotation(rotation, np.ones(1)).as_matrix()[0],
                               rotation, atol=1e-8)
    np.testing.assert_allclose(scaled_rotation(np.eye(3), ratio[:1]).as_matrix()[0],
                               np.eye(3), atol=1e-12)
    return err


def estimate(start, x, y, ratio, focal, symmetric, support):
    rot = start[:3]
    axis = start[3] / np.linalg.norm(start[3])
    basis = tangent_basis(axis)
    if symmetric:
        x, y, ratio = x[support], y[support], ratio[support]
    if len(x) < 8:
        return start, dict(support=len(x), fallback=True, evaluations=0)

    def model(parameters):
        return np.vstack(pose_at(parameters, rot, axis, basis))

    def objective(parameters, scale):
        distances, bilateral = line_distances(model(parameters), x, y, ratio, focal)
        if symmetric:
            return bilateral.ravel()
        return robust_residual(distances[:, None], scale)

    p = np.zeros(5)
    calls = 0
    for scale in ((1.,) if symmetric else SCALES):
        solution = least_squares(objective, p, args=(scale,), max_nfev=30,
                                 xtol=1e-6, ftol=1e-6, gtol=1e-6)
        p = solution.x
        calls += solution.nfev
    return model(p), dict(support=len(x), fallback=False, evaluations=calls)


def fit_pair(job):
    info, ac, intrinsics, start, truth, target = job
    k, kd, dist = intrinsics
    focal = k.diagonal()[:2]
    x, y = bearings(ac[:, :2]), bearings(ac[:, 2:4])
    tau = physical_rows(x, y, kd, dist)
    dt = (info["target_ns"]-info["source_ns"]) * 1e-9
    assert dt > 0
    fraction = READOUT / dt
    ratio = 1 + fraction * (tau[:, 1] - tau[:, 0])
    uniform = np.ones(len(x))
    diag = dict(interval_s=dt, readout_to_interval=fraction)
    if start is not None and len(x):
        diag["composition_error"] = check_times(start[:3], tau, fraction)
        distances, _ = line_distances(start, x, y, uniform, focal)
        support = np.abs(distances) <= 1.
        diag["initial_support"] = int(support.sum())
    else:
        support = np.zeros(len(x), dtype=bool)
    rows = []
    for method in VARIANTS:
        tick = perf_counter()
        model, stats = None, dict(support=0, fallback=False, evaluations=0)
        if start is not None:
            time_ratio = ratio if method.startswith("rate") else uniform
            model, stats = estimate(start, x, y, time_ratio, focal, method.endswith("symmetric"), support)
        elapsed = 1000 * (perf_counter() - tick)
        valid = model is not None and np.isfinite(model).all()
        angles = (180., 180.)
        if valid and truth is not None:
            angles = release.evaluate_R_t(truth[0], truth[1], model[:3], model[3])
        rows.append(dict(**info, method=method, ms=elapsed, valid=bool(valid),
                         rotation=angles[0], translation_axis=angles[1], truth_available=truth is not None,
                         model=model.tolist() if valid else None, **stats))
    tmp = target.with_suffix(".partial")
    tmp.write_text(json.dumps(dict(fits=rows, diagnostic=diag), allow_nan=False) + "\n")
    tmp.replace(target)


def run(args):
    root = Path("data/tum-rsvi")
    seq = args.sequence
    view = args.output / "views/cam1"
    setup_view(root, view, "cam1", seq)
    mocap = _load_mocap(str(root / f"dataset-seq{seq}/mav0/mocap0/data.csv"))
    for stride in (10, 20):
        tag = f"seq{seq}/cam1/stride{stride}"
        dataset = TumRS(str(view), sequences=[seq], strides=[stride], max_pairs=100)
        parent = args.solvers / tag / "MSAC"
        initializer = json.loads((parent / "config.json").read_text())
        out = args.output / tag
        out.mkdir(parents=True, exist_ok=True)
        with h5py.File(args.cache / tag / "acs.h5") as cache:
            extractor = json.loads(cache.attrs["config"])
            assert cache.attrs["complete"] and extractor == initializer["extractor"]
            pairs = extractor["pairs"]
            assert len(pairs) == len(cache["acs"]) == 100
            cfg = dict(extractor=extractor, initializer=initializer, readout_s=READOUT, cauchy_scales=list(SCALES),
                       support_px=1., symmetric_min_points=8, workers=args.workers,
                       code_sha=sha256(Path(__file__).read_bytes()).hexdigest())
            meta = out / "config.json"
            if meta.exists() and json.loads(meta.read_text()) != cfg:
                raise ValueError(meta)
            meta.write_text(json.dumps(cfg, indent=2) + "\n")
            jobs = []
            for i, ids in enumerate(pairs[:1] if args.smoke else pairs):
                target = out / f"{i:03d}.json"
                if target.exists():
                    continue
                source = json.loads((parent / f"{i:03d}-ac_rs_7direct.json").read_text())
                ac = cache["acs"][str(i)]
                ts = [source["source_ns"], source["target_ns"]]
                assert ids == [ac.attrs["id1"], ac.attrs["id2"]] == [f"seq{seq}_{t}" for t in ts]
                info = dict(sequence=seq, camera="cam1", stride=stride, pair=i, source_ns=ts[0],
                            target_ns=ts[1], n_acs=len(ac), match_ms=source["match_ms"],
                            match_gpu=source["gpu"], initial_solver_ms=source["solver_ms"])
                start = np.asarray(source["model"])[:4] if source["valid"] else None
                truth = truth_at(ts, mocap, dataset.T_cam_imu, CENTER_NS)
                jobs.append((info, ac[:], (dataset.K_undist, dataset.K_dist, dataset.dist), start, truth, target))
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as workers:
            for done, _ in enumerate(workers.map(fit_pair, jobs), 1):
                if args.smoke or done % 25 == 0:
                    print(tag, done, flush=True)
        if args.smoke:
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", required=True, type=int)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--solvers", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--smoke", action="store_true")
    cv2.setNumThreads(1)
    run(parser.parse_args())
