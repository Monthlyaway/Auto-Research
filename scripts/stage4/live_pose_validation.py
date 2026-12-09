"""Evaluate immutable during-training snapshots on the full scene-held-out validation list."""
import io
import json
from pathlib import Path
from hashlib import sha256
import time

import cv2
import numpy as np
import torch

import slim_refiner as affine
import train_xfeat_local as xfeat
from openloris_office import digest, freeze
from rsvi_pose_report import auc
from slim_plan import PLAN, STORE, save_json
from train_uncertainty import predict_covariance

ROOT = STORE/"validation-first-snapshots-edge04"


def snapshot(run, tag, minimum):
    dest = ROOT/f"{tag}.pt"
    if not dest.exists():
        while True:
            blob = (run/"last.pt").read_bytes()
            state = torch.load(io.BytesIO(blob), weights_only=False, map_location="cpu")
            if state["progress"][2] >= minimum:
                break
            time.sleep(15)
        tmp = dest.with_suffix(".partial")
        tmp.write_bytes(blob)
        tmp.replace(dest)
    return torch.load(dest, weights_only=False, map_location="cpu")


@torch.inference_mode()
def affine_error(index, sample, model, control):
    p, q = sample["p"], sample["q"]
    assert sha256(p.tobytes()+q.tobytes()).hexdigest() == control["coords_sha256"]
    if len(p) < 7:
        return None
    seed = 76701+index
    order = np.random.RandomState(seed).permutation(len(p))
    cv2.setRNGSeed(seed)
    ks = sample["K"]
    threshold = .5/sum(np.abs(k[:2, :2]).mean() for k in ks)
    try:
        pose = affine.estimate_pose_cv2_ransac(p[order], q[order], *ks, threshold)
    except (cv2.error, AssertionError):
        pose = None
    if pose is None:
        return None
    delta, covariance = predict_covariance(affine.predict(model, sample))
    inv = [np.linalg.inv(k[:2, :2]) for k in ks]
    rays = [np.column_stack(((z-k[:2, 2])@ki.T, np.ones(len(z))))
            for z, k, ki in zip((p, q+delta.cpu().numpy()), ks, inv, strict=True)]
    R, t = affine.central((pose[0], pose[1][:, 0]), *rays, inv, covariance.cpu().numpy().astype(float))
    truth = sample["T"]
    angle = max(affine.compute_pose_error(truth[:3, :3], truth[:3, 3], R, t))
    return float(angle) if np.isfinite(angle) else None


def main():
    ROOT.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    ma, mx = affine.LocationScale().cuda().eval(), xfeat.LocalRefiner().cuda().eval()
    snapshots = {}
    for name, model, run, minimum in (("affineloma", ma, affine.OUT, 2000), ("xfeat", mx, xfeat.OUT, 500)):
        state = snapshot(run, name, minimum)
        model.load_state_dict(state["model"])
        snapshots[name] = dict(sha256=digest(ROOT/f"{name}.pt"), progress=state["progress"])
    pairs = np.load(PLAN/"validation.npy")
    valhash = sha256(pairs.tobytes()).hexdigest()
    assert valhash == json.loads((PLAN/"summary.json").read_text())["validation_sha256"]
    controls = STORE/"validation-control-edge04"
    da, dx = affine.Examples(), xfeat.Dataset()
    freeze(ROOT/"config.json", dict(snapshots=snapshots, evaluation="independent fixed validation; monitor only",
           pairs=len(pairs), validation=valhash, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
           src=digest(Path(__file__)), control_sha256=digest(controls/"config.json")))
    pending = [i for i in range(len(pairs)) if not (ROOT/f"{i:04d}.json").is_file()]
    while pending:
        todo = []
        for i in pending:
            path = controls/f"{i:04d}.json"
            if not path.is_file():
                todo.append(i)
                continue
            control = json.loads(path.read_text())
            ids = pairs[i]
            assert control["ids"] == ids.tolist()
            seed = 76701+i
            a = da.pair(ids, seed, False)
            x = dx.pair(ids, seed, False)
            ex = xfeat.evaluate_pair(mx, x, seed)
            err = {"affine_initial":control["errors"]["initial"], "affine_uniform":control["errors"]["parent"],
                   "affine_learned":affine_error(i, a, ma, control), **{f"xfeat_{k}":v for k, v in ex.items()}}
            save_json(ROOT/f"{i:04d}.json", dict(ids=ids.tolist(), errors=err, n_affine=len(a["p"]), n_xfeat=len(x[0].p)))
        if len(todo) == len(pending):
            time.sleep(30)
        pending = todo
        print("completed", len(pairs)-len(pending), "/", len(pairs), flush=True)
    rows = [json.loads((ROOT/f"{i:04d}.json").read_text()) for i in range(len(pairs))]
    scores = {}
    for arm in rows[0]["errors"]:
        err = [r["errors"][arm] for r in rows]
        scores[arm] = dict(auc=[float(100*auc([90. if v is None else v for v in err], k)) for k in (5, 10, 20)],
                           failed=sum(e is None for e in err))
    save_json(ROOT/"scores.json", dict(snapshots=snapshots, pairs=len(rows), scores=scores))


if __name__ == "__main__":
    main()
