"""Fit and independently evaluate an RGB-only dense/plane correction weight."""

import argparse
import csv
from hashlib import sha256
import json
from time import perf_counter
from pathlib import Path

from movi_partitions import check_partition

import numpy as np
import torch
from torch import nn


ABLATIONS = {
    "flow_spatial": (0, 1, 2, 3, 4),
    "flow_point": (0, 1, 2, 3, 4),
    "appearance_spatial": (5, 6, 7, 10, 11),
    "full_point": tuple(range(12)),
}


class Blend(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode == "scalar":
            self.logit = nn.Parameter(torch.zeros(()))
        elif mode == "triangle_scalar":
            self.logit = nn.Parameter(torch.zeros(1, 3, 1, 1))
        else:
            self.channels = ABLATIONS.get(mode)
            width = len(self.channels) if self.channels is not None else 12
            # 80 hidden channels give the point-only models a similar parameter budget.
            point = mode in {"flow_point", "full_point"}
            hidden = 80 if point else 24
            kernel = 1 if point else 3
            self.weight = nn.Sequential(
                nn.Conv2d(width, hidden, kernel, padding=0 if point else 1),
                nn.SiLU(),
                nn.Conv2d(
                    hidden, hidden, kernel, padding=0 if point else 2, dilation=2
                ),
                nn.SiLU(),
                nn.Conv2d(
                    hidden,
                    3 if mode in ("triangle", "plane_mean_triangle") else 1,
                    kernel,
                    padding=0 if point else 4,
                    dilation=4,
                ),
            )
            nn.init.zeros_(self.weight[-1].weight)
            nn.init.zeros_(self.weight[-1].bias)

    def forward(self, x, dense, plane):
        if self.mode in ABLATIONS:
            x = x[:, self.channels]
        if self.mode in ("centered", "plane_mean_triangle"):
            offset = plane.mean(dim=(2, 3), keepdim=True)
            x = torch.cat((torch.asinh(dense - offset), x[:, 2:].float()), dim=1)
        if self.mode in ("triangle", "triangle_scalar", "plane_mean_triangle"):
            logits = (
                self.logit if self.mode == "triangle_scalar" else self.weight(x.float())
            )
            weights = logits.softmax(dim=1)
            if self.mode == "plane_mean_triangle":
                return (
                    offset
                    + weights[:, :1] * (dense - offset)
                    + weights[:, 1:2] * (plane - offset)
                )
            return weights[:, :1] * dense + weights[:, 1:2] * plane
        w = (self.logit if self.mode == "scalar" else self.weight(x.float())).sigmoid()
        return dense + w * (plane - dense)


def load(paths):
    keys = ("features", "dense", "plane", "truth", "valid")
    joined = {k: [] for k in keys}
    for path in paths:
        with np.load(path) as example:
            for k in keys:
                joined[k].append(torch.from_numpy(example[k]))
    return [torch.cat(joined[k]) for k in keys]


def loss(model, batch):
    x, d, p, t, valid = batch
    pred = model(x, d, p)
    err = torch.linalg.vector_norm(pred - t, dim=1)
    return (err * valid).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)


def save(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def paths(root, split):
    folder = root / split
    names = json.loads((folder / "scenes.json").read_text())
    if len(set(names)) != len(names) or not names:
        raise ValueError(folder)
    return [folder / (n + ".npz") for n in names]


def fingerprints(root, split):
    pairs = json.loads((root / split / "fingerprints.json").read_text())
    return {value for ends in pairs.values() for value in ends}


def train(args):
    torch.manual_seed(args.seed)
    if args.smoke:
        samples = sorted((args.cache / "validation").glob("*.npz"))
        if len(samples) != 2:
            raise ValueError("Need two completed smoke scenes")
        tr, va = samples[:1], samples[1:]
    else:
        tr, va = [paths(args.cache, s) for s in ("train", "validation")]
        if {p.stem for p in tr} & {p.stem for p in va}:
            raise ValueError("Shared scene IDs")
        if fingerprints(args.cache, "train") & fingerprints(args.cache, "validation"):
            raise ValueError("Shared decoded frames between training and validation")
    train_data, val_data = load(tr), load(va)
    model = Blend(args.mode).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    epochs = 2 if args.smoke else 30
    batch = 4 if args.smoke else 24
    cfg = dict(
        seed=args.seed,
        mode=args.mode,
        epochs=epochs,
        batch=batch,
        lr=0.001,
        weight_decay=0.0001,
        train_scenes=[p.stem for p in tr],
        validation_scenes=[p.stem for p in va],
        parameters=sum(p.numel() for p in model.parameters()),
        device=args.device,
        gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
        torch=str(torch.__version__),
        smoke=args.smoke,
        code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    if (out / "config.json").exists() and json.loads(
        (out / "config.json").read_text()
    ) != cfg:
        raise ValueError("Incompatible checkpoint configuration")
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    history = []
    best = float("inf")
    if (out / "latest.pt").exists():
        ck = torch.load(out / "latest.pt", map_location=args.device, weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        history, best = ck["history"], ck["best"]
    for epoch in range(len(history), epochs):
        start = perf_counter()
        order = np.random.default_rng([args.seed, epoch]).permutation(
            len(train_data[0])
        )
        total = 0.0
        model.train()
        for i in range(0, len(order), batch):
            idx = order[i : i + batch]
            obj = loss(model, [t[idx].to(args.device) for t in train_data]).mean()
            opt.zero_grad(set_to_none=True)
            obj.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += obj.item() * len(idx)
        model.eval()
        with torch.inference_mode():
            errs = [
                loss(model, [t[i : i + batch].to(args.device) for t in val_data]).cpu()
                for i in range(0, len(val_data[0]), batch)
            ]
            val = float(torch.cat(errs).mean())
        if not np.isfinite([total, val]).all():
            raise ValueError((total, val))
        history.append(
            dict(
                epoch=epoch + 1,
                train_epe=total / len(order),
                val_epe=val,
                train_validation_seconds=perf_counter() - start,
            )
        )
        if val < best:
            best = val
            save(
                out / "best.pt",
                dict(
                    epoch=epoch + 1,
                    val_epe=val,
                    mode=args.mode,
                    model=model.state_dict(),
                ),
            )
        save(
            out / "latest.pt",
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                history=history,
                best=best,
            ),
        )
        with (out / "curve.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=history[0])
            w.writeheader()
            w.writerows(history)
        print(history[-1], flush=True)
        if args.stop_after_epoch == epoch + 1:
            return


def evaluate(args):
    test = paths(args.cache, "test")
    if len(test) != 999:
        raise ValueError("Incomplete test")
    check_partition(args.cache, args.cache, "test")
    scalar = json.loads(args.fixed_scalar.read_text())
    global_w = float(scalar["weight"])
    if not (
        0 <= global_w <= 1
        and scalar["train_scenes"] == 306
        and scalar["train_pairs"] == 3672
    ):
        raise ValueError("Invalid frozen training scalar")
    models = {}
    for p in args.runs:
        cfg = json.loads((p / "config.json").read_text())
        if cfg["smoke"]:
            raise ValueError("Smoke checkpoint")
        ck = torch.load(p / "best.pt", map_location="cpu", weights_only=True)
        m = Blend(ck["mode"])
        m.load_state_dict(ck["model"], strict=True)
        models[p.name] = m.to(args.device).eval()
    with args.output.with_suffix(".partial.csv").open("w") as f:
        writer = None
        for path in test:
            with np.load(path) as data:
                x, d, p, t, v = [
                    torch.from_numpy(data[k]).to(args.device)
                    for k in ("features", "dense", "plane", "truth", "valid")
                ]
                masks = {
                    "all": v,
                    "moving": v & torch.from_numpy(data["moving"]).to(args.device),
                    "background": v
                    & torch.from_numpy(data["background"]).to(args.device),
                }
                preds = {
                    "dense": d,
                    "plane": p,
                    "half_blend": (d + p) / 2,
                    "exact_train_scalar": d + global_w * (p - d),
                }
                for name, model in models.items():
                    preds[name] = model(x, d, p)
                for name, field in preds.items():
                    err = (field - t).norm(dim=1)
                    for subset, mask in masks.items():
                        counts = mask.sum((1, 2))
                        valid = counts > 0
                        vals = (err * mask).sum((1, 2)) / counts.clamp_min(1)
                        row = dict(
                            scene=path.stem,
                            method=name,
                            subset=subset,
                            pairs=int(valid.sum()),
                            epe=float(vals[valid].mean()) if valid.any() else "",
                        )
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=row)
                            writer.writeheader()
                        writer.writerow(row)
    args.output.with_suffix(".partial.csv").replace(args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        choices=[
            "spatial",
            "scalar",
            "triangle",
            "triangle_scalar",
            "plane_mean_triangle",
            "centered",
            *ABLATIONS,
        ],
        default="spatial",
    )
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--stop-after-epoch", type=int)
    p.add_argument("--runs", type=Path, nargs="+")
    p.add_argument(
        "--fixed-scalar", type=Path, default=Path("results/movi_blend/global.json")
    )
    args = p.parse_args()
    torch.set_num_threads(3)
    if args.runs:
        with torch.inference_mode():
            evaluate(args)
    else:
        train(args)
