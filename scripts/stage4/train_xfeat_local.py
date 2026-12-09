"""Train the target-side XFeat* refiner on all frozen real MegaDepth draws."""
import json
from pathlib import Path
import inspect
from hashlib import sha256
import socket

import cv2
import numpy as np
import torch

from local_pose import refine_pose
from mega_pose import compute_pose_error, estimate_pose_cv2_ransac
from openloris_office import digest, freeze
from rsvi_patch_student import atomic_save
from rsvi_pose_report import auc
from slim_plan import PLAN, STORE, save_json
from slim_refiner import read_view, WARP
from train_uncertainty import objective, predict_covariance
from xfeat_local import Frontend, LocalRefiner, XFeat

OUT = STORE / "refiner-xfeat-star-local-seed66"
BATCH = 6
SEED = 66


class Dataset:
    def __init__(self, frontend=None):
        self.images = json.loads((PLAN/"images.json").read_text())
        self.frontend = Frontend() if frontend is None else frontend

    @torch.no_grad()
    def pair(self, ids, seed, training):
        a, b = [read_view(self.images[int(i)], training) for i in ids]
        m = self.frontend.match((a[0], b[0]), (a[1], b[1]), seed)
        T = b[4] @ np.linalg.inv(a[4])
        if not training:
            cameras = [np.diag([1/v[2][0], 1/v[2][1], 1.]) @ v[3] for v in (a, b)]
            return m, cameras, T
        if not len(m.p):
            return m, None, None
        batch = lambda v: torch.as_tensor(v, device=m.p.device, dtype=torch.float32)[None]
        valid, gt = WARP(m.p[None]*batch(a[2]), a[5], b[5], batch(T), batch(a[3]), batch(b[3]))
        delta = gt[0]/batch(b[2])[0]-m.q
        known = valid[0] & torch.isfinite(delta).all(1)
        return m, known, delta


@torch.inference_mode()
def evaluate_pair(model, sample, seed):
    match, cameras, truth = sample
    p, q = match.p.cpu().numpy(), match.q.cpu().numpy()
    errors = dict.fromkeys(("initial", "uniform", "learned"))
    if len(p) < 7:
        return errors
    order = np.random.RandomState(seed).permutation(len(p))
    cv2.setRNGSeed(seed)
    threshold = .5 / sum(np.abs(k[:2, :2]).mean() for k in cameras)
    try:
        init = estimate_pose_cv2_ransac(p[order], q[order], *cameras, threshold)
    except (cv2.error, AssertionError):
        init = None
    if init is None:
        return errors
    delta, covariance = predict_covariance(model(match))
    start = (init[0], init[1][:, 0])
    unit = np.broadcast_to(np.eye(2), (len(p), 2, 2))
    poses = (start, refine_pose(start, p, q, cameras, unit),
             refine_pose(start, p, q+delta.cpu().numpy(), cameras, covariance.cpu().numpy()))
    for arm, pose in zip(errors, poses, strict=True):
        angle = max(compute_pose_error(truth[:3, :3], truth[:3, 3], *pose))
        errors[arm] = float(angle) if np.isfinite(angle) else None
    return errors


def validate(epoch, model, pairs, data, output=OUT):
    root = output/f"val-{epoch:02d}"
    root.mkdir(exist_ok=True)
    model.eval()
    errors = {k: [] for k in ("initial", "uniform", "learned")}
    for i, ids in enumerate(pairs):
        dst = root/f"{i:04d}.json"
        if not dst.exists():
            seed = 76701+i
            sample = data.pair(ids, seed, False)
            save_json(dst, dict(ids=ids.tolist(), n=len(sample[0].p), errors=evaluate_pair(model, sample, seed)))
        record = json.loads(dst.read_text())
        assert record["ids"] == ids.tolist()
        for arm, values in errors.items():
            angle = record["errors"][arm]
            values.append(90. if angle is None else angle)
    return {arm: [float(100*auc(v, k)) for k in (5, 10, 20)] for arm, v in errors.items()}


def schedule():
    pairs = np.load(PLAN/"train.npy", mmap_mode="r")
    val = np.load(PLAN/"validation.npy")
    plan = json.loads((PLAN/"summary.json").read_text())
    startup = json.loads((PLAN/"startup-order.json").read_text())
    first = startup["first_batch_original_positions"]
    order = np.r_[first, np.delete(np.arange(pairs.shape[1]), first)]
    assert pairs.shape == (19, 36800, 2) and val.shape == (4400, 2)
    assert sha256(pairs.tobytes()).hexdigest() == plan["plan_sha256"]
    assert sha256(pairs[0, order].tobytes()).hexdigest() == startup["actual_epoch1_sha256"]
    assert sha256(val.tobytes()).hexdigest() == plan["validation_sha256"]
    return pairs, val, order, plan, startup


def train(search=False):
    if search:
        from xfeat_search import SearchFrontend, SearchRefiner, search_loss
    output = STORE/"refiner-xfeat-search-seed66" if search else OUT
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    output.mkdir(exist_ok=True)
    pairs, val, first_order, plan, startup = schedule()
    head = (SearchRefiner() if search else LocalRefiner()).cuda()
    data = Dataset(SearchFrontend() if search else None)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.01)
    paths = [Path(__file__), Path(LocalRefiner.forward.__code__.co_filename), Path(refine_pose.__code__.co_filename),
             Path(WARP.__code__.co_filename), Path(read_view.__code__.co_filename),
             Path(objective.__code__.co_filename), Path(XFeat.refine_matches.__code__.co_filename),
             Path("artifacts/upstream/xfeat/weights/xfeat.pt"), PLAN/"images.json"]
    config = dict(plan=plan["plan_sha256"], epoch1=startup["actual_epoch1_sha256"], validation=plan["validation_sha256"],
                  epochs=19, draws_per_epoch=36800, subsets=368, seed=SEED, pair_batch=6, last_batch=2,
                  trainable=sum(x.numel() for x in head.parameters()), budget=500, parents_top_k=4096,
                  parent="released frozen XFeat* dual-scale MNN, source refinement, default confidence > .25",
                  sampling="uniform among valid released proposals, seed+557", precision="FP32",
                  loss="BCE for residual <=8 pixels among depth-valid targets, plus conditional Student-t df=3",
                  select="highest learned pose AUC@5 on all 4400 independent validation draws, earliest tie",
                  schedule="AdamW .001 decay .01, warmup 18400 draws, halve at epochs 6,10,14,16; clip .8",
                  gpu=torch.cuda.get_device_name(), host=socket.gethostname(), torch=str(torch.__version__),
                  opencv=cv2.__version__, sha256={p.name:digest(p) for p in paths})
    if search:
        config.update(model="rank and refine four global target candidates per frozen XFeat* source",
                      loss="categorical soft targets among candidates within 8px plus reject class; localization Student-t per candidate",
                      proposal=digest(Path(SearchFrontend.match.__wrapped__.__code__.co_filename)),
                      supervision=digest(Path(inspect.unwrap(WARP).__code__.co_filename)))
    freeze(output/"config.json", config)
    latest = output/"last.pt"
    epoch = cursor = steps = draws = labeled = 0
    curves = []
    totals = np.zeros(5)
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        assert state["config"] == config
        head.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        epoch, cursor, steps, draws, labeled = state["progress"]
        curves, totals = state["curves"], state["totals"]

    def save():
        progress = (epoch, cursor, steps, draws, labeled)
        atomic_save(latest, dict(config=config, progress=progress, model=head.state_dict(),
                                optimizer=optimizer.state_dict(), curves=curves, totals=totals))
        save_json(output/"progress.json", dict(epoch_index=epoch, cursor=cursor, optimizer_steps=steps,
                                           draws=draws, supervised_pairs=labeled))
        if cursor:
            save_json(output/"intervals"/f"{steps:06}.json", dict(epoch=epoch+1, steps=steps, cursor=cursor,
                      draws=draws, supervised_pairs=labeled, epoch_totals=totals.tolist(),
                      lr=optimizer.param_groups[0]["lr"]))

    (output/"intervals").mkdir(exist_ok=True)
    print("full schedule", output, "resume", epoch, cursor, steps, flush=True)
    while epoch < len(pairs):
        head.train()
        while cursor < pairs.shape[1]:
            size = min(BATCH, pairs.shape[1]-cursor)
            lr = .001*min(1., .01+.99*steps*BATCH/18400)*.5**sum(epoch >= m for m in (6, 10, 14, 16))
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            for rank in range(cursor, cursor+size):
                pos = int(first_order[rank]) if epoch == 0 else rank
                seed = SEED + epoch*pairs.shape[1]+pos
                match, known, delta = data.pair(pairs[epoch, pos], seed, True)
                if known is None or not known.any():
                    continue
                target = delta[known]
                if search:
                    location, acceptance, good = search_loss(head.components(match), target+match.q[known],
                                                             match.targets, known)
                else:
                    good = target.norm(dim=1) <= 8
                    location, acceptance = objective(tuple(v[known] for v in head(match)),
                                                      target.clamp(-10000, 10000), good)
                ((location+acceptance)/size).backward()
                labeled += 1
                totals += [location.detach().item(), acceptance.detach().item(), len(good), good.sum().item(), 1]
            torch.nn.utils.clip_grad_norm_(head.parameters(), .8, error_if_nonfinite=True)
            optimizer.step()
            cursor += size
            draws += size
            steps += 1
            if steps == 1 or steps%50 == 0 or cursor == pairs.shape[1]:
                save()
                print("optimization", steps, "draws", draws, "supervised", labeled, flush=True)
        checkpoint = output/f"epoch-{epoch+1:02d}.pt"
        if not checkpoint.exists():
            atomic_save(checkpoint, dict(epoch=epoch+1, config=config, model=head.state_dict()))
        scores = validate(epoch+1, head, val, data, output)
        curves.append(dict(epoch=epoch+1, steps=steps, draws=draws, labeled_pairs=int(totals[4]),
                           location=float(totals[0]/totals[4]), bce=float(totals[1]/totals[4]), auc=scores))
        save_json(output/"curves.json", curves)
        chosen = max(curves, key=lambda r: r["auc"]["learned"][0])
        save_json(output/"selection.json", dict(epoch=chosen["epoch"], auc=chosen["auc"],
                  sha256=digest(output/f"epoch-{chosen['epoch']:02d}.pt"), validation=config["validation"]))
        epoch += 1
        cursor = 0
        totals.fill(0)
        save()
    assert steps == 116546 and draws == 699200
    (output/"complete").write_text(f"{steps} {draws}\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-search", action="store_true")
    train(parser.parse_args().target_search)
