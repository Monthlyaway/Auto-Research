"""Train the released CamFlow coefficient predictor on exact MOVi-E camera EPE."""

import argparse
import csv
from hashlib import sha256
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from adapt_camflow import log_curve
from camera import load
from camflow_basis_oracle import basis_grid
from learn_tracks import save
from movi_camera import X, Y


class CameraPairs(Dataset):
    def __init__(self, images, labels, split, smoke):
        self.images = images / split
        fingerprints = json.loads((self.images / "fingerprints.json").read_text())
        targets = json.loads((labels / split / "fingerprints.json").read_text())
        if (
            fingerprints != targets
            or len(targets) != {"train": 306, "validation": 250, "test": 999}[split]
        ):
            raise ValueError(("Scene identity mismatch", split))
        self.names = sorted(targets)
        if smoke:
            self.names = self.names[:1]
        self.truth, self.valid = [], []
        for name in self.names:
            with np.load(labels / split / (name + ".npz")) as ds:
                self.truth.append(
                    ds["truth"].transpose(0, 2, 3, 1).reshape(12, -1, 2).copy()
                )
                self.valid.append(ds["valid"].reshape(12, -1))
        if smoke:
            self.limit = 4
        else:
            self.limit = len(self.names) * 12

    def __len__(self):
        return self.limit

    @lru_cache(maxsize=32)
    def frames_for_scene(self, index):
        return np.load(self.images / (self.names[index] + ".npy"), mmap_mode="r")

    def __getitem__(self, i):
        scene, frame = divmod(i, 12)
        patch = np.stack(
            [
                cv2.resize(im, (576, 320))
                for im in self.frames_for_scene(scene)[2 * frame : 2 * frame + 2]
            ]
        )
        return patch, self.truth[scene][frame], self.valid[scene][frame]


def predict(model, basis, patch):
    a, b = patch[:, 0:1], patch[:, 1:2]
    coeff = model.h_net(
        torch.cat([model.fea_extra(a), model.fea_extra(b)], dim=1)
    ).reshape(len(patch), 24)
    return torch.einsum("bq,ncq->bnc", coeff, basis)


def epe(f, t, valid):
    e = torch.linalg.vector_norm(f - t, dim=2)
    return (e * valid).sum(1) / valid.sum(1)


@torch.no_grad()
def evaluate(model, basis, ds, args, verify=False):
    model.eval()
    errors = []
    for i, (patch, t, v) in enumerate(
        DataLoader(ds, batch_size=args.micro, num_workers=args.workers, pin_memory=True)
    ):
        patch = patch.cuda(non_blocking=True)
        f = predict(model, basis, patch)
        if i == 0 and verify:
            full = torch.from_numpy(np.array(ds.frames_for_scene(0)[:2]))[None].cuda()
            actual = model(
                dict(
                    imgs_gray_patch=patch[:1],
                    imgs_gray_full=full,
                    imgs_rgb_full=full[:, 0:1].expand(-1, 6, -1, -1),
                )
            )["flow_f"][0, Y, X].reshape(-1, 2)
            delta = (actual - f[0]).abs().max().item()
            if delta > 2e-3:
                raise ValueError(("Specialist release disagrees", delta))
            print("Official forward max difference in px", delta, flush=True)
        errors.extend(epe(f, t.cuda(), v.cuda()).cpu().tolist())
    return np.asarray(errors)


def run(args):
    torch.manual_seed(args.seed)
    net, _ = load("camflow")
    torch.manual_seed(args.seed)
    basis = torch.tensor(
        basis_grid(Path("data/modern/camflow/basis_24.pt"), (256, 256), Y, X),
        dtype=torch.float32,
        device="cuda",
    )
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if args.test:
        ds = CameraPairs(args.images, args.labels, "test", False)
        records = {}
        for label in ["released", "matched_finetune"]:
            if label == "matched_finetune":
                ck = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
                net.h_net.load_state_dict(ck["model"])
            records[label] = evaluate(net, basis, ds, args, verify=True).reshape(-1, 12)
        with (out / "test.tmp").open("w") as stream:
            w = csv.writer(stream)
            w.writerow(["scene", "source", "released", "matched_finetune"])
            for i, name in enumerate(ds.names):
                for j in range(12):
                    w.writerow(
                        [
                            name,
                            2 * j,
                            records["released"][i, j],
                            records["matched_finetune"][i, j],
                        ]
                    )
        (out / "test.tmp").replace(out / "test.csv")
        return
    tr, va = [
        CameraPairs(args.images, args.labels, s, args.smoke)
        for s in ["train", "validation"]
    ]
    if set(tr.names) & set(va.names):
        raise ValueError("Overlapping partitions")
    epochs, batch = (2, 2) if args.smoke else (10, 8)
    if batch % args.micro:
        raise ValueError("Microbatch must divide effective batch")
    cfg = dict(
        epochs=epochs,
        batch=batch,
        micro=args.micro,
        seed=args.seed,
        smoke=args.smoke,
        lr=1e-5,
        betas=[0.9, 0.99],
        decay=0.8,
        train_scenes=tr.names,
        val_scenes=va.names,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        frozen="feature extractor and uncertainty head",
        supervisor="Kubric exact camera field, forward native-pixel mean EPE",
        code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    config = out / "config.json"
    if config.exists() and json.loads(config.read_text()) != cfg:
        raise ValueError(config)
    config.write_text(json.dumps(cfg, indent=2) + "\n")
    net.fea_extra.requires_grad_(False)
    net.mask_generator.requires_grad_(False)
    opt = torch.optim.Adam(
        [p for p in net.h_net.parameters() if p.requires_grad],
        lr=cfg["lr"],
        betas=tuple(cfg["betas"]),
    )
    epoch = offset = steps = 0
    best = float("inf")
    history = []
    latest = out / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=True)
        net.h_net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        epoch, offset, steps, best, history = [
            ck[k] for k in ["epoch", "offset", "steps", "best", "history"]
        ]
        torch.cuda.set_rng_state(ck["cuda_rng"])
        del ck

    def persist():
        save(
            latest,
            dict(
                model=net.h_net.state_dict(),
                opt=opt.state_dict(),
                epoch=epoch,
                offset=offset,
                steps=steps,
                best=best,
                history=history,
                cuda_rng=torch.cuda.get_rng_state(),
            ),
        )
        log_curve(out / "curve.csv", history)

    def validate():
        nonlocal best
        score = evaluate(net, basis, va, args, verify=(steps == 0)).mean().item()
        if not np.isfinite(score):
            raise ValueError(score)
        if score < best:
            best = score
            save(
                out / "best.pt",
                dict(
                    model=net.h_net.state_dict(),
                    epoch=epoch,
                    steps=steps,
                    val_epe=score,
                ),
            )
        print("epoch", epoch, "steps", steps, "val_epe", score, flush=True)
        return score

    if not history:
        history.append(
            dict(
                epoch=0,
                steps=0,
                train_epe=None,
                val_epe=validate(),
                lr=cfg["lr"],
                step_s=None,
            )
        )
        persist()
    while epoch < epochs:
        net.eval()
        net.h_net.train()
        lr = cfg["lr"] * cfg["decay"] ** epoch
        for g in opt.param_groups:
            g["lr"] = lr
        order = np.random.default_rng([args.seed, epoch]).permutation(len(tr))[offset:]
        loader = DataLoader(
            tr,
            batch_size=args.micro,
            sampler=order,
            num_workers=args.workers,
            pin_memory=True,
        )
        opt.zero_grad(set_to_none=True)
        start = perf_counter()
        partial = 0
        total = 0.0
        for patch, t, v in loader:
            n = len(t)
            goal = min(batch, len(tr) - offset)
            vals = epe(
                predict(net, basis, patch.cuda(non_blocking=True)),
                t.cuda(non_blocking=True),
                v.cuda(non_blocking=True),
            )
            (vals.sum() / goal).backward()
            total += vals.detach().sum().item()
            partial += n
            if partial == goal:
                torch.nn.utils.clip_grad_norm_(
                    net.h_net.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                opt.zero_grad(set_to_none=True)
                steps += 1
                offset += partial
                history.append(
                    dict(
                        epoch=epoch + 1,
                        steps=steps,
                        train_epe=total / partial,
                        val_epe=None,
                        lr=lr,
                        step_s=perf_counter() - start,
                    )
                )
                partial = 0
                total = 0.0
                start = perf_counter()
                if steps % 128 == 0 or steps == args.stop_after:
                    persist()
                    if steps == args.stop_after:
                        return
        epoch += 1
        offset = 0
        history[-1]["val_epe"] = validate()
        persist()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--images", type=Path, default=Path("outputs/movi-gray"))
    p.add_argument("--labels", type=Path, default=Path("outputs/movi-learn-cache-v1"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--test", action="store_true")
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--stop-after", type=int)
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    run(a)
