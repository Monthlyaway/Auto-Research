"""Distill mask-weighted LK motion into the single-pass HomoGAN predictor."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ca_data import ROOT, GROUPS, frames, selected
from ca_homogan import model_and_basis
from ca_tracks import tracks
from ca_update import point_error, update

TRAIN_LIST = Path("artifacts/upstream/ca_train_list.txt")
FRAME_DIR = ROOT / "distill_train_jpeg"


def rank(text):
    return sha256(("distill-v1/" + text).encode()).digest()


def split_pairs(cfg):
    raw = TRAIN_LIST.read_bytes()
    if sha256(raw).hexdigest() != cfg["train_list_sha256"]:
        raise ValueError("Training-list digest mismatch")
    by_video = defaultdict(set)
    for line in raw.decode().splitlines():
        a, b = line.split()
        video, first = a.split("/")
        other, second = b.split("/")
        if other != video:
            raise ValueError("Pair spans videos")
        by_video[video].add((first, second))
    videos = sorted(by_video, key=rank)
    if len(videos) != 218 or set(videos).intersection(
        v for vs in GROUPS.values() for v in vs
    ):
        raise ValueError("Training/test video identity mismatch")
    return {v: sorted(by_video[v]) for v in videos}, videos[22:], videos[:22]


def sample(by_video, videos, count, epoch, seed):
    rows = []
    for v in videos:
        # Use one permutation per cycle. Avoid revisiting pairs until exhausted.
        pairs = by_video[v]
        for i in range(epoch * count, (epoch + 1) * count):
            cycle, j = divmod(i, len(pairs))
            if i == epoch * count or j == 0:
                rng = np.random.default_rng(
                    int.from_bytes(rank(f"{seed}/{v}/{cycle}")[:8], "big")
                )
                perm = rng.permutation(len(pairs))
            a, b = pairs[perm[j]]
            rows.append((FRAME_DIR / v / a, FRAME_DIR / v / b))
    np.random.default_rng(seed + epoch).shuffle(rows)
    return rows


def extract(rows):
    needed = defaultdict(set)
    for pair in rows:
        for p in pair:
            if not p.exists():
                needed[p.parent.name].add(p.name)
    for video, names in needed.items():
        dest = FRAME_DIR / video
        dest.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(
            str(ROOT / "Contant-Aware-DeepH-Data" / "Data" / "Train" / f"{video}.mp4")
        )
        frame_num = 10000
        while names:
            ok, im = cap.read()
            if not ok:
                raise ValueError(f"Missing {len(names)} frames for {video}")
            frame_num += 1
            name = f"{video}_{frame_num}.jpg"
            if name in names:
                tmp = dest / f"{name}.tmp.jpg"
                if not cv2.imwrite(str(tmp), im):
                    raise IOError(tmp)
                tmp.replace(dest / name)
                names.remove(name)
        cap.release()


class Pairs(Dataset):
    def __init__(self, rows, shape):
        self.rows, self.shape = rows, tuple(reversed(shape))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        patches, grays = [], []
        for path in self.rows[i]:
            im = cv2.resize(cv2.imread(str(path)), (640, 360))
            gray = (
                (im - np.array([118.93, 113.97, 102.60]))
                / np.array([69.85, 68.81, 72.45])
            ).mean(axis=2)
            patches.append(cv2.resize(gray, self.shape).astype(np.float32))
            grays.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        return np.stack(patches), np.stack(grays)


def infer(net, patches):
    f0, f1 = [net.fea_extra(x) for x in patches.split(1, dim=1)]
    return net.h_net(torch.cat((f0, f1), dim=1)), f0, f1


@torch.no_grad()
def teacher_targets(net, patches, grays, basis, shape):
    from model.utils import get_warp_flow

    coeff, f0, f1 = infer(net, patches)
    flow = (net.basis * coeff).sum(1).reshape(-1, 2, *shape)
    masks = (
        net.mask_pred(torch.cat((f0, get_warp_flow(f1, flow)), dim=1))[:, 0]
        .cpu()
        .numpy()
    )
    priors = coeff.flatten(1).cpu().numpy()
    targets = []
    for (g0, g1), mask, prior in zip(grays.numpy(), masks, priors):
        src, dst = tracks(g0, g1, basis, prior, 17)
        xy = np.rint(src).astype(int)
        prob = cv2.resize(mask, (640, 360))[xy[:, 1], xy[:, 0]]
        ranks = np.argsort(np.argsort(prob)) / max(1, len(src) - 1)
        weights = (0.1 + ranks**2) / (0.1 + 1 / 3)
        targets.append(
            update(basis, src, dst, prior, scale=0.75, strength=0.05, depth=weights)
        )
    return torch.as_tensor(
        np.array(targets), dtype=torch.float32, device=patches.device
    ), coeff.flatten(1)


def loader(rows, cfg, shape):
    return DataLoader(
        Pairs(rows, shape),
        batch_size=cfg["batch"],
        shuffle=False,
        num_workers=cfg["workers"],
        pin_memory=True,
    )


def append_curve(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")
        f.flush()


def checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def labeled(split, per_video):
    rows, metadata = [], []
    for group, video, paths in selected(split, per_video):
        labels = [np.load(p, allow_pickle=True).item() for p in paths]
        folder = frames(video, {ann[k] for ann in labels for k in ("path1", "path2")})
        for path, ann in zip(paths, labels):
            rows.append((folder / ann["path1"], folder / ann["path2"]))
            metadata.append((group, video, path.stem, np.array(ann["matche_pts"][:6])))
    return rows, metadata


@torch.no_grad()
def evaluate(net, cfg, shape, basis, dataset, dest):
    rows, meta = dataset
    index = 0
    by_group = defaultdict(list)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "video", "pair", "method", "error_px"])
        for patches, _ in loader(rows, cfg, shape):
            coeff = infer(net, patches.cuda())[0].flatten(1).cpu().numpy()
            for w in coeff:
                group, video, pair, pts = meta[index]
                err = point_error(basis, w, pts)
                writer.writerow([group, video, pair, "single_pass", err])
                by_group[group].append(err)
                index += 1
    if index != len(meta):
        raise ValueError("Incomplete evaluation")
    tmp.replace(dest)
    return float(np.mean([np.mean(v) for v in by_group.values()]))


def run(args):
    cfg = json.loads(Path(args.config).read_text())
    seed = args.seed if args.seed is not None else cfg["seed"]
    cfg["seed"] = seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    groups, train_v, val_v = split_pairs(cfg)
    if args.smoke:
        train_v, val_v = train_v[:2], val_v[:1]
        cfg.update(
            epochs=2,
            pairs_per_video_epoch=4,
            validation_pairs_per_video=2,
            checkpoint_steps=1,
            workers=0,
        )
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    spec = dict(
        config=cfg,
        train_videos=train_v,
        validation_videos=val_v,
        smoke=args.smoke,
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
    )
    manifest = out / "config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise ValueError("Resume configuration differs")
    manifest.write_text(json.dumps(spec, indent=2) + "\n")
    teacher, params, grid = model_and_basis()
    student, _, _ = model_and_basis()
    # Retain frozen normalization statistics throughout fine-tuning.
    teacher.requires_grad_(False)
    student.mask_pred.requires_grad_(False)
    basis = grid.permute(2, 3, 1, 0).cpu().numpy()
    G = grid[:, :, 12::24, 12::24].reshape(8, 2, -1)
    opt = torch.optim.AdamW(
        [p for p in student.parameters() if p.requires_grad],
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )
    epoch = offset = global_step = 0
    best_score = float("inf")
    resume = out / "latest.pt"
    if resume.exists():
        state = torch.load(resume, weights_only=True, map_location="cpu")
        student.load_state_dict(state["student"])
        opt.load_state_dict(state["optimizer"])
        epoch, offset, global_step, best_score = (
            state[k] for k in ("epoch", "offset", "step", "best_score")
        )
        print("Resuming", epoch, offset, global_step, flush=True)
    dev = labeled("dev", 1 if args.smoke else 30)
    val_rows = sample(groups, val_v, cfg["validation_pairs_per_video"], 0, seed)
    extract(val_rows)
    if not (out / "baseline_dev.csv").exists():
        print(
            "Baseline dev",
            evaluate(
                teacher, cfg, params.crop_size, basis, dev, out / "baseline_dev.csv"
            ),
            flush=True,
        )

    def state(e, k):
        return dict(
            epoch=e,
            offset=k,
            step=global_step,
            best_score=best_score,
            student=student.state_dict(),
            optimizer=opt.state_dict(),
        )

    # Rewinding to the last atomic checkpoint may leave future log lines.
    curve = out / "curve.jsonl"
    if curve.exists():
        kept = [
            r
            for line in curve.read_text().splitlines()
            if (r := json.loads(line))["step"] <= global_step
            and (r["kind"] != "validation" or r["epoch"] <= epoch)
        ]
        curve.write_text("".join(json.dumps(r) + "\n" for r in kept))
    while epoch < cfg["epochs"]:
        epoch_rows = sample(groups, train_v, cfg["pairs_per_video_epoch"], epoch, seed)
        extract(epoch_rows)
        train_loader = loader(epoch_rows[offset:], cfg, params.crop_size)
        for patches, grays in train_loader:
            patches = patches.cuda()
            target, prior = teacher_targets(
                teacher, patches, grays, basis, params.crop_size
            )
            coeff = infer(student, patches)[0].flatten(1)
            flow_diff = torch.einsum("bi,icn->bcn", coeff - target, G)
            loss = torch.nn.functional.smooth_l1_loss(
                flow_diff, torch.zeros_like(flow_diff), beta=cfg["huber_beta_px"]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                student.parameters(), cfg["gradient_clip"], error_if_nonfinite=True
            )
            opt.step()
            global_step += 1
            offset += len(patches)
            if global_step % 16 == 0 or args.smoke or global_step == 1:
                append_curve(
                    curve,
                    dict(
                        kind="train",
                        epoch=epoch + 1,
                        step=global_step,
                        loss=loss.item(),
                        grad=float(norm),
                    ),
                )
            if global_step % cfg["checkpoint_steps"] == 0:
                checkpoint(resume, state(epoch, offset))
                print("Checkpoint", epoch + 1, offset, global_step, flush=True)
                if args.stop_after_step == global_step:
                    return
        with torch.no_grad():
            errors, orig = [], []
            for patches, grays in loader(val_rows, cfg, params.crop_size):
                patches = patches.cuda()
                target, prior = teacher_targets(
                    teacher, patches, grays, basis, params.crop_size
                )
                coeff = infer(student, patches)[0].flatten(1)
                for output, values in [(coeff, errors), (prior, orig)]:
                    resid = torch.einsum("bi,icn->bcn", output - target, G)
                    values.extend(resid.norm(dim=1).mean(dim=1).cpu().tolist())
        score = evaluate(
            student,
            cfg,
            params.crop_size,
            basis,
            dev,
            out / f"dev_epoch_{epoch + 1}.csv",
        )
        row = dict(
            kind="validation",
            epoch=epoch + 1,
            step=global_step,
            dev_px=score,
            teacher_epe=float(np.mean(errors)),
            original_teacher_epe=float(np.mean(orig)),
        )
        append_curve(curve, row)
        print(row, flush=True)
        epoch += 1
        offset = 0
        epoch_file = out / f"epoch_{epoch}.pt"
        checkpoint(
            epoch_file, dict(student=student.state_dict(), epoch=epoch, dev_px=score)
        )
        if score < best_score:
            best_score = score
            tmp = out / "best.tmp"
            if tmp.exists():
                tmp.unlink()
            os.link(epoch_file, tmp)
            tmp.replace(out / "best.pt")
        checkpoint(resume, state(epoch, 0))
    best = torch.load(out / "best.pt", weights_only=True, map_location="cpu")
    student.load_state_dict(best["student"])
    test = dev if args.smoke else labeled("test", 0)
    print(
        "Held-out",
        evaluate(student, cfg, params.crop_size, basis, test, out / "test.csv"),
        "frozen",
        evaluate(
            teacher, cfg, params.crop_size, basis, test, out / "baseline_test.csv"
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="scripts/registration/distill/v1.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--stop-after-step",
        type=int,
        help="Exercise the checkpoint resume path in a smoke run.",
    )
    run(parser.parse_args())
