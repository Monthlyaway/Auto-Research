"""Compare released affine solvers and covariance-weighted fits on frozen Penn observations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np

from openloris_office import digest, freeze
from penn_camera import Camera, CENTER, GAPS, SEQUENCES, SENSORS, SIZE, WH
from rsvi_covariance import fit
from rsvi_solve import release
from rsvi_two_frame import bearings


@lru_cache(maxsize=2)
def camera(sensor):
    return Camera(sensor)


def row_gradient(cam, pixels):
    # Differentiate the calibrated native row with respect to the virtual pinhole pixels.
    delta = .01 * np.eye(2)
    return np.stack([(cam.project(pixels+d)[..., 1] - cam.project(pixels-d)[..., 1])
                     / (.02 * WH[1]) for d in delta], axis=-1)


def affine_start(ac, focal, scan_derivative, use_lm):
    options = SimpleNamespace(sampler="PROSAC", scoring="MAGSAC" if use_lm else "MSAC",
                              lo="NestedRANSAC", fo="LSQ", min_iterations=50, max_iterations=1000)
    config = release.build_config(options, 1/focal)
    model, inliers, _ = release.run_rs_ac_7direct(ac, scan_derivative, [SIZE, SIZE]*2, config,
                                                  float(use_lm), "ba" if use_lm else "pc")
    ok = model is not None and len(inliers) >= 7 and np.isfinite(model).all() and np.linalg.norm(model[3]) > 1e-12
    return model[:4] if ok else None, len(inliers)


def solve(job):
    point_path, aux_path, old_path, dest, sensor, expected_frames, expected_stamps = job
    cam = camera(sensor)
    with np.load(point_path) as points, np.load(aux_path) as aux:
        assert str(aux["parent_sha"]) == digest(point_path)
        np.testing.assert_array_equal(points["idx"], aux["idx"])
        idx = points["idx"]
        assert len(np.unique(idx)) == len(idx) == 500
        pixels = np.stack([points[k][idx] for k in ("p", "q")], axis=1).astype(float)
        times = points["rows"][idx, :, 1]
        seed = int(points["seed"])
        assert points["frames"].tolist() == expected_frames and points["stamps"].tolist() == expected_stamps
        assert str(points["stream"]) == sensor
        jac = aux["jac"]
        precision = aux["precision"].astype(float)
        match_ms, aux_ms = float(aux["match_ms"]), float(aux["aux_ms"])
    base = json.loads(old_path.read_text())
    assert (base["frames"], base["stamps"], base["stream"]) == (expected_frames, expected_stamps, sensor)
    far, = [row for row in base["rows"] if row["method"] == "far"]
    np.testing.assert_allclose(times, (cam.project(pixels)[..., 1] + .5)/WH[1] - .5, atol=3e-7, rtol=0)
    grad = row_gradient(cam, pixels)
    x, y = [bearings((p-CENTER)/cam.focal) for p in pixels.transpose(1, 0, 2)]
    full = np.linalg.inv(precision)
    assert np.linalg.eigvalsh(full).min() > 0 and np.isfinite(grad).all()
    eye = np.broadcast_to(np.eye(2), full.shape)
    trace = full.trace(axis1=-2, axis2=-1)[..., None, None]/2 * np.eye(2)
    shuffled = full[np.random.default_rng(seed+811).permutation(len(full))]
    ac = np.zeros((len(x), 12))
    ac[:, :4] = np.column_stack((x[:, :2], y[:, :2]))
    ac[:, [6, 9, 7, 10]] = jac.reshape(-1, 4)
    ac[:, 4:6] = (pixels[..., 1] + .5)/SIZE - .5
    starts = {"far": (np.array(far["model"]) if far["valid"] else None, far["fit_ms"])}
    rows = []
    def save(name, model, initial_ms, fit_ms, **extra):
        ok = model is not None and np.isfinite(model).all() and np.linalg.norm(model[3]) > 1e-12
        rows.append(dict(method=name, valid=bool(ok), model=model.tolist() if ok else None,
                         initial_ms=initial_ms, fit_ms=fit_ms, **extra))

    slope = float(cam.focal*np.median(grad[..., 1]))
    for name, physical, lm in (("7ac_example", False, False), ("7ac_affine_lm", False, True),
                               ("7ac_physical_lm", True, True)):
        if physical:
            ac[:, 4:6] = times
        tic = perf_counter()
        m, n = affine_start(ac, cam.focal, slope if physical else cam.focal/SIZE, lm)
        ms = 1000*(perf_counter()-tic)
        save(name, m, ms, 0., n_inliers=n)
        starts[name] = m, ms

    for name, start, cov, mode in (
        ("central_cov", "far", full, "central"), ("angular_identity", "far", eye, "angular"),
        ("angular_trace", "far", trace, "angular"), ("angular_shuffle", "far", shuffled, "angular"),
        ("angular_cov", "far", full, "angular"), ("7ac_angular_cov", "7ac_example", full, "angular"),
        ("7ac_central_cov", "7ac_example", full, "central"),
    ):
        m, init_ms = starts[start]
        tic = perf_counter()
        ratio, omega = None, None
        if m is not None:
            m, ratio, omega = fit(m, x, y, times, grad, np.full(2, cam.focal), cov, mode)
        save(name, m, init_ms, 1000*(perf_counter()-tic), variance_ratio=ratio, omega=omega)
    tmp = dest.with_suffix(".partial")
    tmp.write_text(json.dumps(dict(frames=expected_frames, stamps=expected_stamps, stream=sensor, rows=rows,
                                   match_ms=match_ms, aux_ms=aux_ms, physical_scan_derivative=slope),
                              allow_nan=False)+"\n")
    tmp.replace(dest)


def run(args):
    tag = Path(args.sensor)/args.sequence
    points = Path("outputs/penn-matches")/tag
    aux = Path("outputs/penn-precision")/tag
    base = Path("outputs/penn-solvers")/tag
    out = Path("outputs/penn-precision-solvers")/tag
    out.mkdir(parents=True, exist_ok=True)
    for folder in (points, aux, base):
        assert int((folder/"complete").read_text()) == 288
    cfg, parent, base_cfg = [json.loads((p/"config.json").read_text()) for p in (aux, points, base)]
    assert cfg["parent"] == parent == base_cfg["matcher"]
    selection = parent["selection"]
    assert (selection["sensor"], selection["sequence"]) == (args.sensor, args.sequence)
    freeze(out/"config.json", dict(matcher=parent, precision=cfg, baseline=base_cfg, source=digest(Path(__file__)),
                                   weights=digest(Path(fit.__code__.co_filename)), solver=digest(Path(release.pysuperansac.__file__)),
                                   workers=args.workers))
    jobs = []
    for i in selection["anchors"]:
        for gap in GAPS:
            stem = f"{i:06d}_{gap:02d}"
            dst = out/(stem+".json")
            if dst.exists():
                continue
            frames = [i, i+gap]
            jobs.append((points/(stem+".npz"), aux/(stem+".npz"), base/(stem+".json"), dst, args.sensor,
                         frames, [selection["times"][str(j)] for j in frames]))
    with ProcessPoolExecutor(args.workers) as pool:
        for _ in pool.map(solve, jobs[:1] if args.smoke else jobs):
            pass
    if not args.smoke:
        assert len(list(out.glob("??????_??.json"))) == 288
        (out/"complete").write_text("288\n")
    print(tag, "smoke" if args.smoke else 288, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sensor", choices=SENSORS)
    parser.add_argument("sequence", choices=SEQUENCES)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    cv2.setNumThreads(1)
    run(parser.parse_args())
