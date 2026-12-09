"""Paired live evaluation of the validation-selected XFeat* refiner and RoMa v2 presets."""
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch

from common import corner_error
from covariance import refit as refit_homography
from evaluate import robust
from mega_uncertainty import central
from mega_pose import compute_pose_error, estimate_pose_cv2_ransac
from openloris_office import digest, freeze
from rsvi_pose_report import auc
from rsvi_romav2 import RoMaV2
from slim_refiner import wait_for
from slim_refiner_bench import inputs, jobs
from summarize import auc as corner_auc
from train_uncertainty import predict_covariance
from train_xfeat_local import OUT as TRAIN
from xfeat_local import Frontend, LocalRefiner

ARMS = ("xfeat_initial", "xfeat_uniform", "xfeat_learned", "roma_fast", "roma_turbo", "roma_precise")
ABLATIONS = ("xfeat_coords", "xfeat_weight", "xfeat_shuffled")
FAST_NATIVE = "roma_fast_5000_initial"


def active_peers():
    raw = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                                  text=True)
    return {int(s) for s in raw.splitlines() if s.strip().isdigit()} - {os.getpid()}


def idle():
    while active_peers():
        time.sleep(45)


def synced():
    torch.cuda.synchronize()
    return perf_counter()


def control_order(index):
    # Balanced Latin square for six arms. Consecutive pairs rotate both launch
    # position and the preceding competitor, within a six-pair block.
    indices = (0, 1, 5, 2, 4, 3)
    return [ARMS[(j+index)%len(ARMS)] for j in indices]


def read_dense(bench, files):
    images, scored_hw, transforms = [], [], []
    for path in files:
        with Image.open(path) as image:
            rgb = np.array(image.convert("RGB"))
        h, w = rgb.shape[:2]
        if bench == "hpatches":
            s = 480/min(h, w)
            size = round(w*s), round(h*s)
            rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            sx, sy = size[0]/w, size[1]/h
            S = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1.]])
            hw = rgb.shape[:2]
        else:
            s = 1200/max(h, w) if bench == "megadepth" else 480/min(h, w)
            S = np.diag([s, s, 1.])
            hw = h*s, w*s
        images.append(rgb)
        scored_hw.append(hw)
        transforms.append(S)
    return images, scored_hw, transforms


def estimate(bench, p, q, delta, cov, shapes, transforms, ks, gt, seed, trial, arm):
    revised = q+delta if arm in ("xfeat_learned", "xfeat_coords", "xfeat_shuffled") else q
    initial_only = arm in ("xfeat_initial", FAST_NATIVE)
    weighted = arm in ("xfeat_learned", "xfeat_weight", "xfeat_shuffled", "roma_fast", "roma_precise", "roma_turbo")
    weights = cov if weighted else np.broadcast_to(np.eye(2), (len(p), 2, 2))
    if arm == "xfeat_shuffled":
        weights = weights[np.random.default_rng(seed+811).permutation(len(q))]
    if bench == "hpatches":
        result = robust(p, q, 3.)
        if result is not None and not initial_only:
            result = refit_homography(p, revised, np.zeros_like(weights), weights, result, shapes[0],
                                      "full" if weighted else "uniform")
        return result
    cameras = [s@k for s, k in zip(transforms, ks, strict=True)]
    perm = np.random.RandomState(seed+4001+trial).permutation(len(q))
    cv2.setRNGSeed(seed+trial)
    threshold = .5/sum(np.abs(k[:2, :2]).mean() for k in cameras)
    try:
        init = estimate_pose_cv2_ransac(p[perm], q[perm], *cameras, threshold)
    except (cv2.error, AssertionError):
        init = None
    if init is None:
        return None
    start = init[0], init[1][:, 0]
    if initial_only or len(p) < 7:
        return start
    inv = [np.linalg.inv(k[:2, :2]) for k in cameras]
    rays = [np.column_stack(((xy-k[:2, 2])@ki.T, np.ones(len(p))))
            for xy, k, ki in zip((p, revised), cameras, inv, strict=True)]
    return central(start, *rays, inv, weights)


def score(bench, pose, gt, transforms, shapes):
    if pose is None:
        return None
    if bench == "hpatches":
        value = corner_error(pose, transforms[1]@gt@np.linalg.inv(transforms[0]), shapes[0])
    else:
        value = max(compute_pose_error(*gt, *pose))
    return float(value) if np.isfinite(value) else None


@torch.inference_mode()
def pipeline(bench, arm, job, front, head, roma, seed):
    key, files, ks, gt = job
    cap = 1000 if bench == "hpatches" else 500
    torch.manual_seed(seed)
    if arm.startswith("roma"):
        roma.apply_setting(arm.split("_")[1])
    begin = synced()
    if arm.startswith("xfeat"):
        images, shapes, cameras = inputs(bench, files)
        trans = [s for _, s in cameras]
        t1 = synced()
        if arm == "xfeat_learned":
            m = front.match(images, [s[::-1] for s in shapes], seed, cap, features=True)
            p, q = m.p, m.q
        else:
            # Unmodified release, including both scales and its source-side fine matcher.
            arrays = [torch.from_numpy(im)[None, None].cuda().float()/255 for im in images]
            p0, q0 = front.parent.match_xfeat_star(*arrays, top_k=4096)
            mask = np.ones(len(p0), dtype=bool)
            for xy, hw in zip((p0, q0), shapes, strict=True):
                mask &= ((xy >= 0) & (xy < hw[::-1])).all(1)
            ids = np.flatnonzero(mask)
            if len(ids) > cap:
                ids = np.sort(np.random.default_rng(seed+557).choice(ids, cap, replace=False))
            p, q = p0[ids], q0[ids]
        t2 = synced()
        if arm == "xfeat_learned":
            if len(p):
                delta, cov = predict_covariance(head(m))
                delta, cov = delta.cpu().numpy(), cov.cpu().numpy().astype(float)
            else:
                delta, cov = np.zeros((0, 2)), np.zeros((0, 2, 2))
            p, q = p.cpu().numpy(), q.cpu().numpy()
        else:
            delta, cov = np.zeros_like(q), np.broadcast_to(np.eye(2), (len(q), 2, 2))
        # XFeat keypoints use integer pixel centers. Transform centers through
        # the two resizes and then into the benchmark's edge/center origin.
        a, b = (m[0][:2, :2] for m in cameras)
        offset = .5 if bench != "megadepth" else 0.
        p, q = (p+.5)@a.T-offset, (q+.5)@b.T-offset
        delta, cov = delta@b.T, b@cov@b.T
    else:
        images, shapes, trans = read_dense(bench, files)
        t1 = synced()
        preds = roma.match(*images)
        matches, _, aa, bb = roma.sample(preds, 5000)
        p, q = roma.to_pixel_coordinates(matches, *shapes[0], *shapes[1])
        if bench != "megadepth":
            p, q = p-.5, q-.5
        # Common caps after native balanced sampling. Fast native initializes
        # directly from all 5000 points.
        if arm != FAST_NATIVE:
            idx = np.sort(np.random.default_rng(seed+557).choice(len(p), min(cap, len(p)), replace=False))
            p, q = p[idx], q[idx]
        p, q = p.cpu().numpy(), q.cpu().numpy()
        t2 = synced()
        if arm == FAST_NATIVE:
            cov = np.broadcast_to(np.eye(2), (len(p), 2, 2))
        else:
            prec = bb[idx] if roma.bidirectional else torch.stack((aa[idx], bb[idx]), 1)
            # Precision is in the square prediction chart. Only within-pair
            # relative scale enters the normalized geometric objective.
            eig, vec = np.linalg.eigh(prec.cpu().numpy().astype(float))
            cov = (vec*(1/eig.clip(1.e-6))[:, None, :]) @ vec.transpose(0, 2, 1)
            wh = np.array(shapes[1][::-1])/max(shapes[1])
            cov *= wh[:, None]*wh[None, :]
        delta = np.zeros_like(q)
    t3 = synced()
    args = (bench, p, q, delta, cov, shapes, trans, ks, gt, seed)
    pose = estimate(*args, 0, arm)
    t4 = synced()
    timing = dict(read_ms=(t1-begin)*1000, match_ms=(t2-t1)*1000, refine_features_ms=(t3-t2)*1000,
                  solve_ms=(t4-t3)*1000, end_to_end_ms=(t4-begin)*1000)
    return args, score(bench, pose, gt, trans, shapes), timing


def summarize(root, bench, pairs):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, timings = [], []
    for i, (key, *_) in enumerate(pairs):
        rec = json.loads((root/f"{i:04d}.json").read_text())
        assert rec["key"] == list(key)
        for arm, values in rec["arms"].items():
            for trial, error in enumerate(values["errors"]):
                rows.append(dict(i=i, split=key[0] if bench == "hpatches" else "all", arm=arm,
                                 trial=trial, points=values["points"], error=error))
            if "time" in values:
                timings.append(dict(i=i, arm=arm, **values["time"]))
    table, times = pd.DataFrame(rows), pd.DataFrame(timings)
    table.to_csv(root/"trials.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    times.to_csv(root/"times.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    summary = []
    groups = [("all", table)]
    if bench == "hpatches":
        groups.extend(table.groupby("split", sort=True))
    for split, group in groups:
        for arm, gr in group.groupby("arm"):
            thresholds = (3, 5, 10) if bench == "hpatches" else (5, 10, 20)
            errors = gr.error.fillna(np.inf if bench == "hpatches" else 90.).to_numpy()
            metrics = (corner_auc(errors, thresholds) if bench == "hpatches"
                       else [100*auc(errors, k) for k in thresholds])
            tt = times[(times.arm == arm) & times.i.isin(gr.i)]
            summary.append(dict(split=split, arm=arm, pairs=gr.i.nunique(), trials=len(gr), failures=gr.error.isna().sum(),
                                median_points=gr.points.median(), **{f"auc{k}":v for k, v in zip(thresholds, metrics)},
                                **{f"{k}_{label}":tt[k].quantile(q) for k in tt if k.endswith("_ms") and len(tt)
                                   for q, label in ((.5, "median"), (.9, "p90"))}))
    sums = pd.DataFrame(summary)
    sums.to_csv(root/"summary.csv", index=False)
    timed = sums[sums.split == ("test" if bench == "hpatches" else "all")].dropna(subset=["end_to_end_ms_median"])
    x, y = "end_to_end_ms_median", "auc3" if bench == "hpatches" else "auc5"
    plot, ax = plt.subplots(figsize=(7, 4.6), layout="constrained")
    for _, row in timed.iterrows():
        ax.scatter(row[x], row[y], label=row.arm)
    frontier = timed.sort_values([x, y], ascending=[True, False])
    frontier = frontier[frontier[y] > frontier[y].cummax().shift(fill_value=-np.inf)]
    ax.plot(frontier[x], frontier[y], linewidth=.8, color=".4")
    ax.set(xlabel="Median end-to-end latency (ms, RTX 4090 D)", ylabel="Corner AUC@3 px (%)" if bench == "hpatches"
           else "Pose AUC@5° (%)", title=bench)
    ax.legend(fontsize=8)
    plot.savefig(root/"pareto.png", dpi=160)
    plt.close(plot)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-search", action="store_true")
    args = parser.parse_args()
    training = TRAIN.parent/"refiner-xfeat-search-seed66" if args.target_search else TRAIN
    wait_for(training/"complete")
    if args.target_search:
        wait_for(TRAIN/"deployment-edge04"/"complete")
    idle()
    selection = json.loads((training/"selection.json").read_text())
    ckpt = training/f"epoch-{selection['epoch']:02d}.pt"
    assert digest(ckpt) == selection["sha256"]
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    if args.target_search:
        from xfeat_search import SearchFrontend, SearchRefiner
        front, head = SearchFrontend(), SearchRefiner().cuda().eval()
    else:
        front, head = Frontend(), LocalRefiner().cuda().eval()
    head.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
    roma = RoMaV2().eval()
    for bench in ("megadepth", "scannet", "hpatches"):
        root = training/"deployment-edge04"/bench
        root.mkdir(exist_ok=True, parents=True)
        pairs = list(jobs(bench))
        all_arms = (*ARMS, FAST_NATIVE)
        trials = 1 if bench == "hpatches" else 5
        assert len(pairs) == (540 if bench == "hpatches" else 1500)
        freeze(root/"config.json", dict(bench=bench, pairs=len(pairs), trials=trials, selection=selection,
               source=digest(Path(__file__)), train_config=digest(training/"config.json"), host=socket.gethostname(),
               gpu=torch.cuda.get_device_name(), cpu=next(x.split(":", 1)[1].strip() for x in
               Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")),
               torch=str(torch.__version__), cv2=cv2.__version__, weights=digest(Path("checkpoints/modern/hub/checkpoints/romav2.0.1.pt")),
               arms=list(all_arms), interleaving="six-arm Latin square plus native Fast rotated through all positions",
               inputs="XFeat grayscale; RoMa native RGB; HPatches both score on short side 480",
               solver="raw 0.5px OpenCV five-point or 3px PoseLib H; same archived central covariance-aware pose refit for all refined arms",
               sampling="fixed native proposals per pair; five independent solver permutations for pose, one for H",
               accuracy="matched-budget paired control; 500 pose or 1000 H, extra Fast all-5000 initial-only arm",
               timing="fresh images through final solve, first trial; exclude GT error; all pointwise sampling included",
               warmup="two actual pairs per timed arm; independent images decoded in every measured pipeline",
               shared_timing="check CUDA compute processes before and after each pair, retry if occupied"))
        for arm in all_arms:
            for job in pairs[:2]:
                pipeline(bench, arm, job, front, head, roma, 19000)
        for i, job in enumerate(pairs):
            dst = root/f"{i:04d}.json"
            if dst.exists():
                assert json.loads(dst.read_text())["key"] == list(job[0])
                continue
            seed = 26701+i
            order = control_order(i)
            order.insert(i%7, FAST_NATIVE)
            while True:
                idle()
                arms, hashes = {}, {}
                for arm in order:
                    args, err, timing = pipeline(bench, arm, job, front, head, roma, seed)
                    _, p, q, _, _, shapes, trans, _, gt, _ = args
                    if arm.startswith("xfeat"):
                        hashes[arm] = sha256(p.tobytes()+q.tobytes()).hexdigest()
                    variants = (arm, *ABLATIONS) if arm == "xfeat_learned" else (arm,)
                    for method in variants:
                        errors = []
                        for trial in range(trials):
                            errors.append(err if trial == 0 and method == arm else
                                          score(bench, estimate(*args, trial, method), gt, trans, shapes))
                        arms[method] = dict(errors=errors, points=len(p))
                        if method == arm:
                            arms[method]["time"] = timing
                assert len(set(hashes.values())) == 1, (i, hashes)
                if not active_peers():
                    break
            freeze(dst, dict(key=list(job[0]), order=order, arms=arms, parent_coords=hashes["xfeat_initial"]))
            if (i+1)%100 == 0:
                print(bench, i+1, flush=True)
        summarize(root, bench, pairs)
    (training/"deployment-edge04"/"complete").write_text("3540 pairs per arm\n")


if __name__ == "__main__":
    main()
