"""Evaluate the conditional target uncertainty released with one-direction RoMa v2 presets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from openloris_office import digest, freeze
from rsvi_affine_tangent import row_value_grad
from rsvi_covariance import fit
from rsvi_gap_cheirality import decompose
from rsvi_roma import TumRS, setup_view
from rsvi_romav2 import RoMaV2
from rsvi_solve import CENTER_NS, _load_mocap, release, truth_at
from rsvi_two_frame import bearings

PRESETS = ("fast", "turbo")
MODES = ("symmetric_identity", "target_identity", "target_cov", "target_trace",
         "target_shuffle", "constant_source", "central_target_cov")
ROOT = Path("outputs/rsvi-forward-precision")


def observe(net, ds, i, preset, seed):
    net.apply_setting(preset)
    assert not net.bidirectional
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    start = perf_counter()
    images = [ds._load_and_undistort(ds.data[i]["img_path"+str(j)]) for j in (1, 2)]
    loaded = perf_counter()
    field = net.match(*[cv2.cvtColor(im, cv2.COLOR_GRAY2RGB) for im in images])
    pts, _, first, second = net.sample(field, 500)
    assert first.shape == second.shape == (500, 2)
    precision = torch.stack((first, second), dim=1)
    grid = field["warp_AB"][0]
    h, w = grid.shape[:2]
    indices = ((pts[:, :2]+1)*pts.new_tensor([w, h])/2-.5).round().long()
    assert torch.equal(precision, field["precision_AB"][0, indices[:, 1], indices[:, 0]])
    assert torch.equal(pts[:, 2:], grid[indices[:, 1], indices[:, 0]])
    k = ds.K_undist
    pixels = [v.cpu().numpy() for v in net.to_pixel_coordinates(pts, ds.height, ds.width, ds.height, ds.width)]
    rays = [(v-k[:2, 2])/k.diagonal()[:2] for v in pixels]
    prec = precision.float().cpu().numpy()
    torch.cuda.synchronize()
    matched = perf_counter()
    cv2.setRNGSeed(seed)
    e, mask = cv2.findEssentialMat(*rays, np.eye(3), method=cv2.RANSAC, prob=.99999, threshold=2/sum(k.diagonal()[:2]))
    model, _, _ = decompose(e, *rays, mask, 1e9)
    valid = model is not None and np.isfinite(model).all() and np.linalg.norm(model[3]) > 1e-12
    end = perf_counter()
    return dict(xy=np.column_stack(rays), precision=prec, model=model if valid else np.zeros((4, 3)),
                valid=bool(valid), decode_ms=1000*(loaded-start), match_ms=1000*(matched-loaded),
                init_ms=1000*(end-matched), ids=[ds.data[i]["id1"], ds.data[i]["id2"]])


def solve_modes(obs, intrinsics, size, seed, modes):
    k, kd, distortion = intrinsics
    x, y = [bearings(v) for v in np.split(obs["xy"], 2, axis=1)]
    precision = obs["precision"].astype(float)
    assert np.isfinite(precision).all() and np.linalg.eigvalsh(precision).min() > 0
    aspect = np.asarray(size)/max(size)
    target = np.linalg.inv(precision)*aspect[:, None]*aspect[None, :]
    trace = target.trace(axis1=-2, axis2=-1)/2
    times, grad = row_value_grad(x, y, k, kd, distortion)
    eye = np.broadcast_to(np.eye(2), target.shape)
    zero = np.zeros_like(eye)
    out = []
    for mode in modes:
        if mode == "symmetric_identity":
            left, right = eye, eye
        elif mode == "target_identity":
            left, right = zero, eye
        elif mode == "target_trace":
            left, right = zero, eye*trace[:, None, None]
        elif mode == "target_shuffle":
            left, right = zero, target[np.random.default_rng(seed+811).permutation(len(target))]
        elif mode == "constant_source":
            left, right = eye*np.median(trace), target
        else:
            assert mode in ("central_target_cov", "target_cov")
            left, right = zero, target
        tic = perf_counter()
        model = None
        if obs["valid"]:
            model, _, _ = fit(obs["model"], x, y, times, grad, k.diagonal()[:2], np.stack((left, right), axis=1),
                              "central" if mode == "central_target_cov" else "angular")
        ok = model is not None and np.isfinite(model).all()
        out.append(dict(mode=mode, model=model.tolist() if ok else None, fit_ms=1000*(perf_counter()-tic)))
    return out


def score(row, truth):
    if row["model"] is None:
        r, t = 180., 180.
    else:
        m = np.array(row["model"])
        r, t = release.evaluate_R_t(*truth[:2], m[:3], m[3])
    row.update(rotation=r, translation_axis=t)


def save_json(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, allow_nan=False)+"\n")
    tmp.replace(path)


def solve_job(job):
    archive, dst, intrinsics, size, seed, ids, gt, reference = job
    with np.load(archive) as data:
        assert data["ids"].tolist() == ids
        rows = solve_modes(data, intrinsics, size, seed, MODES)
        replay = None
        if reference is not None:
            expected = reference["initial_model"]
            assert (expected is not None) == bool(data["valid"])
            if expected is not None:
                replay = float(np.max(abs(data["model"]-expected)))
                np.testing.assert_allclose(data["model"], expected, rtol=0, atol=1e-9)
        costs = {v:float(data[v]) for v in ("init_ms", "match_ms", "decode_ms")}
    for row in rows:
        score(row, gt)
    save_json(dst, dict(ids=ids, rows=rows, start_replay_max=replay, **costs))


def run(args):
    seq = args.sequence
    root = Path("data/tum-rsvi")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    stage = args.stage
    device = torch.cuda.get_device_name() if stage != "solve" else "cpu"
    freeze(out/(stage+"-config.json"), dict(stage=stage, source=digest(Path(__file__)), device=device,
           presets=PRESETS, modes=MODES, torch=str(torch.__version__), opencv=cv2.__version__,
           matcher=digest(Path(RoMaV2.match.__code__.co_filename)), weights=digest(Path("checkpoints/modern/hub/checkpoints/romav2.0.1.pt")),
           fitter=digest(Path(fit.__code__.co_filename)), derivative=digest(Path(row_value_grad.__code__.co_filename))))
    net = None
    if stage != "solve":
        torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
        net = RoMaV2(RoMaV2.Cfg(setting="fast")).eval()
    view = out/"views/cam1"
    setup_view(root, view, "cam1", seq)
    mocap = _load_mocap(str(root/f"dataset-seq{seq}/mav0/mocap0/data.csv"))
    for gap in (10, 20):
        tag = f"seq{seq}/cam1/stride{gap}"
        folder = out/tag
        folder.mkdir(parents=True, exist_ok=True)
        ds = TumRS(str(view), sequences=[seq], strides=[gap], max_pairs=100)
        assert len(ds) == 100
        intrinsics = (ds.K_undist, ds.K_dist, ds.dist)
        size = (ds.width, ds.height)
        expected = 20 if stage == "timing" else 200
        jobs = []
        if stage in ("solve", "timing"):
            assert int((folder/"match.complete").read_text()) == 200
        def get_obs(i, preset):
            return observe(net, ds, i, preset, 912+seq*10000+gap*100+i)
        if stage == "timing" and gap == 10:
            for preset in PRESETS:
                solve_modes(get_obs(1, preset), intrinsics, size, 1, ("target_cov",))
        for i, pair in enumerate(ds.data):
            if stage == "timing" and i%10:
                continue
            seed = 912+seq*10000+gap*100+i
            ids = [pair["id1"], pair["id2"]]
            gt = truth_at([int(t.split("_")[1]) for t in ids], mocap, ds.T_cam_imu, CENTER_NS)
            assert gt is not None
            for preset in np.random.default_rng(seed+3517).permutation(PRESETS):
                stem = f"{i:03d}-{preset}"
                archive = folder/(stem+".npz")
                if stage == "match":
                    if archive.exists():
                        continue
                    obs = get_obs(i, preset)
                    tmp = archive.with_suffix(".partial")
                    with tmp.open("wb") as f:
                        np.savez_compressed(f, **obs)
                    tmp.replace(archive)
                else:
                    dst = folder/(stem+"."+stage+".json")
                    if dst.exists():
                        continue
                    if stage == "solve":
                        ref = None
                        if seq >= 6:
                            earlier = json.loads((Path("outputs/rsvi-fast-dense")/tag/f"{i:03d}.json").read_text())
                            assert earlier["ids"] == ids
                            ref, = [r for r in earlier["rows"] if r["method"] == preset+"_5pt"]
                        jobs.append((archive, dst, intrinsics, size, seed, ids, gt, ref))
                    else:
                        start = perf_counter()
                        obs = get_obs(i, preset)
                        row, = solve_modes(obs, intrinsics, size, seed, ("target_cov",))
                        elapsed = 1000*(perf_counter()-start)
                        with np.load(archive) as old:
                            for key in ("xy", "precision", "model", "valid"):
                                np.testing.assert_array_equal(old[key], obs[key])
                        score(row, gt)
                        save_json(dst, dict(ids=ids, row=row, wall_ms=elapsed,
                                            **{k:obs[k] for k in ("decode_ms", "match_ms", "init_ms")}))
            if args.smoke and i == 0:
                break
        if jobs:
            with ProcessPoolExecutor(args.workers) as pool:
                for _ in pool.map(solve_job, jobs):
                    pass
        if args.smoke:
            print(stage, tag, "smoke", flush=True)
            return
        files = list(folder.glob("???-*.npz" if stage == "match" else "???-*."+stage+".json"))
        assert len(files) == expected
        (folder/(stage+".complete")).write_text(f"{expected}\n")
        print(stage, tag, len(files), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("match", "solve", "timing"))
    p.add_argument("--sequence", type=int, required=True)
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--smoke", action="store_true")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        run(p.parse_args())
