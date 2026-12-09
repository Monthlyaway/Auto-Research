"""Attribute geometry improvements to target choice and subpixel correction at fixed XFeat* sources."""
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from local_pose import refine_pose
from openloris_office import digest, freeze
from slim_plan import PLAN, STORE, save_json
from slim_refiner import read_view, output_path, WARP
from train_uncertainty import predict_covariance
from xfeat_search import SearchFrontend, SearchRefiner
from xfeat_teacher_validation import finite_error, initialize

TRAIN = STORE/"refiner-xfeat-search-seed66"
OUT = STORE/"validation-xfeat-search-step1000-edge04"
ARMS = ("initial", "uniform", "rank", "original_refined", "rank_refined", "learned", "oracle_rank")


@torch.inference_mode()
def evaluate(i, ids, names, front, model):
    seed = 76701+i
    a, b = [read_view(names[idx], True) for idx in ids]
    m = front.match((a[0], b[0]), (a[1], b[1]), seed)
    p, q = m.p.cpu().numpy(), m.q.cpu().numpy()
    ks = [np.diag([1/v[2][0],1/v[2][1],1.])@v[3] for v in (a,b)]
    truth = b[4]@np.linalg.inv(a[4])
    errors = dict.fromkeys(ARMS)
    aux = dict(points=len(p), selected_different=0, known=0, good_original=0, good_any=0, good_selected=0)
    start = initialize(p, q, ks, seed)
    errors["initial"] = finite_error(start, truth)
    if len(p):
        pred, logits, sigma, rho = model.components(m)
        unit = np.broadcast_to(np.eye(2), (len(p), 2, 2))
        rows = torch.arange(len(p), device=m.p.device)
        winner = logits[:,:-1].argmax(1)
        prob = logits.softmax(1)[rows,winner].clamp(1.e-6,1-1.e-6)
        revised = pred[rows, winner]
        _, cov = predict_covariance((revised-m.q, torch.logit(prob), sigma[rows,winner], rho[rows,winner]))
        def batch(x):
            return torch.as_tensor(x, device=m.p.device, dtype=torch.float32)[None]
        known, projected = WARP(m.p[None]*batch(a[2]), a[5], b[5], batch(truth), batch(a[3]), batch(b[3]))
        target = projected[0]/batch(b[2])[0]
        dist = (target[:,None]-m.targets).norm(dim=-1)
        known = known[0] & dist.isfinite().all(1)
        nearest = dist.argmin(1)
        good = known & (dist.amin(1) <= 8)
        aux.update(known=int(known.sum()), selected_different=int((winner != 0).sum()),
                   good_original=int((known & (dist[:,0]<=8)).sum()), good_any=int(good.sum()),
                   good_selected=int((known & (dist[rows,winner]<=8)).sum()))
        choices = dict(uniform=(m.q,unit), rank=(m.targets[rows,winner],unit), original_refined=(pred[:,0],unit),
                       rank_refined=(revised,unit), learned=(revised,cov.cpu().numpy()),
                       oracle_rank=(torch.where(good[:,None],m.targets[rows,nearest],m.q),unit))
        if start is not None:
            for arm, (coords, weight) in choices.items():
                errors[arm] = finite_error(refine_pose(start,p,coords.cpu().numpy(),ks,weight),truth)
    return dict(ids=ids.tolist(), **aux, errors=errors)


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    snapshot = OUT/"snapshot.pt"
    if not snapshot.exists():
        while True:
            src = TRAIN/"last.pt"
            with src.open("rb") as f:
                state = torch.load(f, map_location="cpu", weights_only=False)
                if state["progress"][2] >= 1000:
                    f.seek(0)
                    tmp = snapshot.with_suffix(".partial")
                    tmp.write_bytes(f.read())
                    tmp.replace(snapshot)
                    break
            time.sleep(10)
    state = torch.load(snapshot, map_location="cpu", weights_only=False)
    model = SearchRefiner().cuda().eval()
    model.load_state_dict(state["model"])
    front = SearchFrontend()
    pairs = np.load(PLAN/"validation.npy")
    names = json.loads((PLAN/"images.json").read_text())
    freeze(OUT/"config.json", dict(snapshot=digest(snapshot), steps=state["progress"][2],
           train_config=digest(TRAIN/"config.json"), validation=state["config"]["validation"],
           src=digest(Path(__file__)), gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
           metric="same raw 0.5px OpenCV start and bounded validation refit for all arms; failures at 90 degrees",
           oracle="choose closest unrefined hypothesis on depth-valid rows with <=8px residual; otherwise original"))
    pending = [i for i in range(len(pairs)) if not (OUT/f"{i:04d}.json").is_file()]
    ready = set()
    while pending:
        for idx in {v for i in pending for v in pairs[i]}-ready:
            image, depth = names[idx][:2]
            if output_path(image).exists() and (STORE/"depth"/depth).exists():
                ready.add(idx)
        left = []
        for i in pending:
            if all(v in ready for v in pairs[i]):
                save_json(OUT/f"{i:04d}.json", evaluate(i, pairs[i], names, front, model))
            else:
                left.append(i)
        if len(left) == len(pending):
            time.sleep(30)
        pending = left
        print("pairs", len(pairs)-len(pending), flush=True)
    from rsvi_pose_report import auc
    rows = [json.loads((OUT/f"{i:04d}.json").read_text()) for i in range(len(pairs))]
    scores = {}
    for arm in ARMS:
        values = [r["errors"][arm] for r in rows]
        scores[arm] = dict(failures=sum(x is None for x in values),
                           auc=[float(100*auc([90. if x is None else x for x in values], k)) for k in (5,10,20)])
    save_json(OUT/"scores.json", dict(pairs=len(rows), scores=scores))
    print(scores, flush=True)


if __name__ == "__main__":
    main()
