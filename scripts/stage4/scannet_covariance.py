"""Replay the released affine matcher and evaluate frozen target covariances on ScanNet-1500."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from covariance_transfer import frozen_models, predict
from mega_uncertainty import central
from openloris_office import digest, freeze
from rsvi_loma import AffineLoMaB, LoMa
from loma.geometry import compute_pose_error

DATA = Path("data/scannet1500")
PARENT = Path("outputs/scannet1500-matches/affineloma")
START = Path("outputs/scannet1500-solvers/affineloma")
OUT = Path("outputs/stage4-scannet-covariance")
CASES = ("raw", "corrected", "weight", "both", "shuffled")


@torch.inference_mode()
def predict_pairs():
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    torch.set_float32_matmul_precision("highest")
    nets, hashes = frozen_models()
    matcher = LoMa(AffineLoMaB()).eval()
    freeze(OUT/"predict.json", dict(weights=hashes, parent=digest(PARENT/"config.json"),
           matcher=digest(Path(matcher.match.__code__.co_filename)), predictor=digest(Path(predict.__code__.co_filename)),
           gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), source=digest(Path(__file__))))
    with np.load(DATA/"test.npz") as z:
        keys = z["name"]
    assert int((PARENT/"complete").read_text()) == len(keys) == 1500
    for i, key in enumerate(keys):
        dst = OUT/f"{i:04d}.npz"
        if dst.exists():
            continue
        with np.load(PARENT/dst.name) as z:
            np.testing.assert_array_equal(z["key"], key)
            idx, seed = z["idx"], int(z["seed"])
            parent_p, parent_q = z["p"], z["q"]
        scene, sub, a, b = map(int, key)
        assert sub == 0
        files = [DATA/f"scans_test/scene0{scene}_00/color/{n}.jpg" for n in (a, b)]
        torch.manual_seed(seed)
        p, q, jac = matcher.match(*map(str, files), return_affine=True)
        np.testing.assert_array_equal(p, parent_p)
        np.testing.assert_array_equal(q, parent_q)
        images = [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in files]
        torch.cuda.synchronize()
        tic = perf_counter()
        delta, cov = predict(nets, images, p[idx], q[idx], jac[idx])
        torch.cuda.synchronize()
        with dst.with_suffix(".partial").open("wb") as f:
            np.savez_compressed(f, key=key, idx=idx, delta=delta, cov=cov, jac=jac[idx],
                                predict_ms=1000*(perf_counter()-tic), parent_sha=digest(PARENT/dst.name))
        dst.with_suffix(".partial").replace(dst)
        if i % 100 == 0:
            print("replayed", i, flush=True)
    (OUT/"predict.complete").write_text("1500\n")


def solve(job):
    i, key, truth = job
    file = OUT/f"{i:04d}.npz"
    with np.load(PARENT/file.name) as z, np.load(file) as pred:
        assert str(pred["parent_sha"]) == digest(PARENT/file.name)
        np.testing.assert_array_equal(key, pred["key"])
        np.testing.assert_array_equal(z["idx"], pred["idx"])
        assert np.all(z["scales"] == 1.)
        p, q = [z[k][z["idx"]] for k in ("p","q")]
        delta, cov, k, seed = pred["delta"], pred["cov"].astype(float), z["k"], int(z["seed"])
    kinv = np.linalg.inv(k[:2,:2])
    def rays(v):
        return np.column_stack(((v-k[:2,2]) @ kinv.T, np.ones(len(v))))
    x, y, revised = map(rays, (p, q, q+delta))
    eye = np.broadcast_to(np.eye(2), cov.shape)
    shuffled = cov[np.random.default_rng(seed+811).permutation(len(p))]
    variants = dict(raw=(y,eye), corrected=(revised,eye), weight=(y,cov), both=(revised,cov), shuffled=(revised,shuffled))
    base = json.loads((START/file.with_suffix(".json").name).read_text())
    assert base["key"] == key.tolist() and base["i"] == i
    starts = [r for r in base["rows"] if r["method"] == "raw_native"]
    assert [r["trial"] for r in starts] == list(range(5))
    rows = []
    for r in starts:
        m = np.asarray(r["model"]) if r["valid"] else None
        for method, (target, covariance) in variants.items():
            tic = perf_counter()
            pose = central((m[:3],m[3]), x,target,[kinv,kinv],covariance) if m is not None and len(x)>=7 else None
            ms = 1000*(perf_counter()-tic)
            valid = pose is not None and np.isfinite(pose[0]).all() and np.isfinite(pose[1]).all()
            et, er = compute_pose_error(*pose,truth[:,:3],truth[:,3]) if valid else (90.,90.)
            rows.append(dict(method=method,trial=r["trial"],valid=bool(valid),et=float(et),er=float(er),fit_ms=ms))
    freeze(file.with_suffix(".json"), dict(i=i,key=key.tolist(),n=len(x),rows=rows))


def fit_pairs():
    assert int((OUT/"predict.complete").read_text()) == int((START/"complete").read_text()) == 1500
    freeze(OUT/"fit-config.json", dict(previous=digest(START/"config.json"), predictor=digest(OUT/"predict.json"),
           optimizer=digest(Path(central.__code__.co_filename)), seed="archived raw_native for each trial", cases=CASES))
    with np.load(DATA/"test.npz") as z:
        jobs = [(i,k,t.reshape(3,4)) for i,(k,t) in enumerate(zip(z["name"],z["rel_pose"],strict=True))
                if not (OUT/f"{i:04d}.json").exists()]
    with ProcessPoolExecutor(8) as pool:
        for i,_ in enumerate(pool.map(solve,jobs,chunksize=3)):
            if i%100==0:
                print("fit",i,flush=True)
    assert len(list(OUT.glob("????.json"))) == 1500
    (OUT/"fit.complete").write_text("1500\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("predict","fit"))
    stage = parser.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    predict_pairs() if stage == "predict" else fit_pairs()
