"""Combine pairwise rolling epipolar constraints at exposures observed in multiple pairs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import cv2
import h5py
import numpy as np
from scipy.optimize import least_squares, minimize

from openloris_office import digest, freeze
from rsvi_affine_tangent import gradients, row_value_grad
from rsvi_angular_modes import pose_at
from rsvi_covariance import point_variance
from rsvi_solve import CENTER_NS, TumRS, _load_mocap, release, truth_at
from rsvi_two_frame import RATE_SCALE, SCALES, bearings, robust_residual, tangent_basis


def linearize(edge):
    start = perf_counter()
    if not edge["valid"]:
        return np.zeros((6, 6)), np.zeros(6), 0.
    w = edge["omega"].reshape(-1)
    pose = edge["model"]
    basis = tangent_basis(pose[3])
    def residual(v):
        r, t = pose_at(v, pose[:3], pose[3], basis)
        value, dx, dy = gradients(r, t, (v[5:]+w).reshape(2, 3), *edge["geometry"])
        return value / np.sqrt(point_variance(dx, dy, edge["cov"]))
    here = residual(np.zeros(11))
    step = 1e-6
    delta = np.eye(11)*step
    jac = np.column_stack([(residual(d)-residual(-d))/(2*step) for d in delta])
    weights = 1/np.sqrt(1+(here/SCALES[-1])**2)
    jpose = jac[:, :5]*weights[:, None]
    terms = np.column_stack((jac[:, 5:], here))*weights[:, None]
    reduced = terms-jpose@np.linalg.lstsq(jpose, terms, rcond=1e-10)[0]
    a = reduced[:, :6]
    h = a.T@a
    # The resulting objective uses absolute endpoint displacements, in camera axes.
    g = a.T@reduced[:, 6]-h@w
    return h, g, 1000*(perf_counter()-start)


def share(nodes, factors, repeated):
    n = int(nodes.max()+1)
    h = np.zeros((n*3, n*3))
    g = np.zeros(n*3)
    degree = np.bincount(nodes.ravel(), minlength=n)
    indices = (nodes[..., None]*3+np.arange(3)).reshape(-1, 6)
    for idx, (local_h, local_g, _) in zip(indices, factors, strict=True):
        h[np.ix_(idx, idx)] += local_h
        g[idx] += local_g
    prior = degree if repeated else np.ones(n)
    h.flat[::len(g)+1] += np.repeat(prior, 3)/RATE_SCALE**2
    initial = np.linalg.solve(h, -g)
    objective = lambda z: (.5*z@(h@z)+g@z, h@z+g)
    if np.max(abs(initial)) > .3:
        result = minimize(objective, initial.clip(-.3, .3), jac=True, method="L-BFGS-B",
                          bounds=[(-.3, .3)]*len(g), options={"maxiter":3000,"ftol":1e-14,"gtol":1e-7})
        if not result.success:
            raise RuntimeError(result.message)
        initial = result.x
    return initial.reshape(n, 3)[nodes]


def refit(job):
    edge, candidates = job
    x, y, tau, grad, focal = edge["geometry"]
    pose = edge["model"]
    rows = []
    for name, w in candidates.items():
        tic = perf_counter()
        model = None
        if edge["valid"]:
            basis = tangent_basis(pose[3])
            def fun(v, scale):
                r, t = pose_at(v, pose[:3], pose[3], basis)
                value, dx, dy = gradients(r, t, w, x, y, tau, grad, focal)
                pixel = value/np.sqrt(point_variance(dx, dy, edge["cov"]))
                return robust_residual(pixel[:, None], scale)
            v = np.zeros(5)
            for scale in SCALES:
                v = least_squares(fun, v, args=(scale,), max_nfev=30, xtol=1e-6, ftol=1e-6, gtol=1e-6).x
            r, t = pose_at(v, pose[:3], pose[3], basis)
            model = np.vstack((r, t))
        elapsed = 1000*(perf_counter()-tic)
        rot, axis = (180., 180.) if model is None else release.evaluate_R_t(*edge["truth"][:2], model[:3], model[3])
        rows.append(dict(method=name, rotation=rot, translation_axis=axis, omega=w.tolist(),
                         model=model.tolist() if model is not None else None, fit_ms=elapsed))
    return rows


def read_edges(seq, smoke):
    mocap = _load_mocap(f"data/tum-rsvi/dataset-seq{seq}/mav0/mocap0/data.csv")
    edges, configs = [], {}
    for gap in (10, 20):
        ds = TumRS("outputs/rsvi-fit-romav2/views/cam1", sequences=[seq], strides=[gap], max_pairs=100)
        tag = f"seq{seq}/cam1/stride{gap}"
        folder = Path("outputs/rsvi-covariance")/tag
        cfg = json.loads((folder/"config.json").read_text())
        configs[tag] = cfg
        assert int((folder/"complete").read_text()) == 100
        with h5py.File(Path("outputs/rsvi-romav2")/tag/"acs.h5") as f:
            assert f.attrs["complete"] and json.loads(f.attrs["config"]) == cfg["matcher"]
            for i in range(4 if smoke else 100):
                ids = cfg["matcher"]["pairs"][i]
                parent = json.loads((folder/f"{i:03d}.json").read_text())
                assert ids == parent["ids"] == [ds.data[i]["id1"], ds.data[i]["id2"]]
                row, = [r for r in parent["rows"] if r["method"] == "angular_cov"]
                ac = f["acs"][str(i)]
                assert ids == [ac.attrs["id1"], ac.attrs["id2"]]
                x, y = bearings(ac[:, :2]), bearings(ac[:, 2:4])
                tau, grad = row_value_grad(x, y, ds.K_undist, ds.K_dist, ds.dist)
                diag = f["diagnostics"][str(i)]
                precision = np.stack([diag[k][:] for k in ("precision_a","precision_b")], axis=1).astype(float)
                aspect = np.array([ds.width, ds.height])/max(ds.width, ds.height)
                covariance = np.linalg.inv(precision)*aspect[:, None]*aspect[None, :]
                previous = json.loads((Path("outputs/rsvi-fit-romav2")/tag/f"{i:03d}.json").read_text())
                gyro, = [r for r in previous if r["method"] == "gyro_rates"]
                stamps = [int(t.split("_")[1]) for t in ids]
                assert [gyro["source_ns"], gyro["target_ns"]] == stamps
                truth = truth_at(stamps, mocap, ds.T_cam_imu, CENTER_NS)
                assert truth is not None and parent["truth_available"]
                assert gyro["omega"] is not None
                edges.append(dict(gap=gap, i=i, ids=ids, truth=truth, gyro=np.asarray(gyro["omega"]).reshape(2, 3),
                                  valid=row["valid"], model=np.asarray(row["model"]) if row["valid"] else None,
                                  cov=covariance/(row["median_variance_ratio"] or 1.),
                                  omega=np.asarray(row["omega"]).reshape(2, 3) if row["valid"] else np.zeros((2,3)),
                                  prior_scores=[row["rotation"],row["translation_axis"]],
                                  geometry=(x,y,tau,grad,ds.K_undist.diagonal()[:2])))
    return edges, configs


def run(a):
    seq = a.sequence
    out = a.output/f"seq{seq}"
    out.mkdir(parents=True, exist_ok=True)
    edges, configs = read_edges(seq, a.smoke)
    freeze(out/"config.json", dict(sources=configs, solver=digest(Path(__file__)), fit=digest(Path(gradients.__code__.co_filename)),
                                   prior=RATE_SCALE, scales=SCALES, workers=a.workers, smoke=a.smoke))
    names, indices = np.unique(np.array([e["ids"] for e in edges]), return_inverse=True)
    nodes = indices.reshape(len(edges), 2)
    valid = np.array([e["valid"] for e in edges])
    original = np.array([e["omega"] for e in edges])
    gyro = np.array([e["gyro"] for e in edges])
    degree = np.bincount(nodes.ravel(), minlength=len(names))
    measured = np.zeros((len(names), 3))
    np.add.at(measured, nodes.ravel(), gyro.reshape(-1,3))
    measured /= degree[:, None]
    np.testing.assert_allclose(measured[nodes], gyro, atol=1e-10, rtol=0)
    total = np.zeros((len(names), 3))
    np.add.at(total, nodes[valid].ravel(), original[valid].reshape(-1,3))
    available = np.bincount(nodes[valid].ravel(), minlength=len(names))
    mean = total/np.maximum(available[:, None], 1)
    with ProcessPoolExecutor(a.workers) as pool:
        factors = list(pool.map(linearize, edges))
        shuf = np.arange(len(nodes))
        rng = np.random.default_rng(2841+seq)
        for gap in (10,20):
            ids = np.array([j for j,e in enumerate(edges) if e["gap"]==gap])
            shuf[ids] = rng.permutation(ids)
        start = perf_counter()
        shared = share(nodes, factors, False)
        graph_ms = 1000*(perf_counter()-start)
        repeated = share(nodes, factors, True)
        shuffled = share(nodes[shuf], factors, False)
        separate = np.stack([share(np.array([[0, 1]]), [f], False)[0] for f in factors])
        estimates = dict(fixed_original=original, averaged=mean[nodes], shared=shared, repeated_prior=repeated,
                         shuffled_association=shuffled, unshared=separate, measured_gyro=gyro)
        jobs = []
        for j,e in enumerate(edges):
            dst = out/f"{e['gap']:02d}-{e['i']:03d}.json"
            if dst.exists():
                continue
            jobs.append((dst, j, (e,{key:w[j] for key,w in estimates.items()})))
        for (path,j,(e,_)),rows in zip(jobs,pool.map(refit,[job[2] for job in jobs]),strict=True):
            tmp = path.with_suffix(".partial")
            tmp.write_text(json.dumps(dict(sequence=seq,gap=e["gap"],pair=e["i"],ids=e["ids"],valid=e["valid"],
                         original_scores=e["prior_scores"],gyro=gyro[j].tolist(),degree=degree[nodes[j]].tolist(),
                         linearize_ms=factors[j][2],rows=rows),allow_nan=False)+"\n")
            tmp.replace(path)
    freeze(out/"recording.json", dict(exposures=len(names), degree_histogram=np.bincount(degree).tolist(), edges=len(edges),
                                      gyro_max_repeat_delta=float(np.max(abs(measured[nodes]-gyro)))))
    (out/"graph_ms.txt").write_text(f"{graph_ms}\n")
    assert len(list(out.glob("??-???.json")))==len(edges)
    (out/"complete").write_text(f"{len(edges)}\n")
    print(seq,len(edges),len(names),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sequence", type=int, required=True)
    p.add_argument("--output", type=Path, default=Path("outputs/rsvi-shared-exposure"))
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--smoke", action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
