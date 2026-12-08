"""Learn correspondence reliability through the robust camera-motion fit."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from consistency import tangent


def geometry(h, w):
    def design(xs, ys):
        x, y = np.meshgrid(xs, ys)
        return torch.from_numpy(
            tangent(np.stack((x, y), -1).astype(np.float32), (h, w)).reshape(-1, 2, 8)
        )

    query = design(np.arange(8, w, 16), np.arange(8, h // 2, 16))
    reg = design(np.arange(12, w, 24), np.arange(12, h, 24)).reshape(-1, 8)
    return query, 0.05 * (reg.T @ reg) / (reg.shape[0] // 2)


def prepare_record(d):
    shape = (int(d["height"]), int(d["width"]))
    return dict(
        B=torch.from_numpy(tangent(d["src"], shape)),
        delta=torch.from_numpy(d["delta"]),
        feature=torch.from_numpy(d["features"]),
        rank=torch.from_numpy(d["ranks"]),
    )


def padded(records, device):
    out = {
        k: pad_sequence([r[k] for r in records], batch_first=True).to(device)
        for k in ("B", "delta", "feature", "rank")
    }
    sizes = torch.tensor([len(r["B"]) for r in records], device=device)
    out["valid"] = (
        torch.arange(out["B"].shape[1], device=device)[None, :] < sizes[:, None]
    )
    out["valid"] &= sizes[:, None] >= 12
    return out


class TrackWeights(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode == "point":
            self.net = nn.Sequential(
                nn.Linear(11, 32),
                nn.SiLU(),
                nn.Linear(32, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        elif mode == "strength":
            self.log_strength = nn.Parameter(torch.zeros(()))

    def forward(self, r, reg):
        base = (0.1 + r["rank"].square()) / (0.1 + 1 / 3)
        if self.mode == "point":
            gain = self.net(r["feature"]).squeeze(-1)
            base = base * torch.exp(4 * torch.tanh(gain / 4))
        elif self.mode == "strength":
            base = base * torch.exp(4 * torch.tanh(self.log_strength / 4))
        elif self.mode == "uniform":
            base = torch.ones_like(base)
        B = r["B"]
        weights = base * r["valid"] / r["valid"].sum(1, keepdim=True).clamp_min(1)
        coeff = B.new_zeros(B.shape[0], 8)
        for _ in range(8):
            residual = (B @ coeff[:, None, :, None]).squeeze(-1) - r["delta"]
            rw = weights * (1 + residual.square().sum(-1) / 0.75**2).pow(-2)
            Bt = (B * rw[:, :, None, None]).reshape(B.shape[0], -1, 8).transpose(1, 2)
            lhs = Bt @ B.reshape(B.shape[0], -1, 8) + reg
            rhs = (Bt @ residual.reshape(B.shape[0], -1, 1)).squeeze(-1) + coeff @ reg
            coeff = coeff - torch.linalg.solve(lhs, rhs.unsqueeze(-1)).squeeze(-1)
        return coeff


def records(args):
    paths = sorted(Path(args.cache).glob("*.npz"))
    if not args.smoke and len(paths) != 9568:
        raise ValueError(f"Expected 9568 gyro examples, found {len(paths)}")
    items = {}
    hashes = {}
    shape = None
    for p in paths:
        with np.load(p) as d:
            i = int(p.stem)
            current = int(d["height"]), int(d["width"])
            if shape and current != shape:
                raise ValueError((shape, current))
            shape = current
            items[i] = dict(**prepare_record(d), target=torch.from_numpy(d["target"]))
            hashes[i] = set(d["hashes"].tolist())
    keys = sorted(items)
    if args.smoke:
        return items, keys[:-2], keys[-2:], shape, {}
    # Exclude exact decoded test frames, checking both RGB/BGR conventions.
    test = np.load(args.benchmark, allow_pickle=True)
    test_hashes = {
        sha256(im.tobytes()).hexdigest()
        for r in test
        for k in ("img1", "img2")
        for im in (r[k], r[k][..., ::-1])
    }
    blocks = sorted(
        {i // 100 for i in keys},
        key=lambda i: sha256(f"ghof-tracks-v1/{i}".encode()).digest(),
    )[:10]
    test_overlap = [i for i in keys if hashes[i] & test_hashes]
    allowed = sorted(set(keys) - set(test_overlap))
    val = [i for i in allowed if i // 100 in blocks]
    val_images = set().union(*(hashes[i] for i in val))
    train_candidates = [i for i in allowed if i // 100 not in blocks]
    val_overlap = [i for i in train_candidates if hashes[i] & val_images]
    train = sorted(set(train_candidates) - set(val_overlap))
    return (
        items,
        train,
        val,
        shape,
        dict(
            val_blocks=blocks,
            test_image_overlap=test_overlap,
            val_image_overlap=val_overlap,
        ),
    )


def losses(model, items, ids, query, reg, device):
    sample = [items[int(i)] for i in ids]
    coeff = model(padded(sample, device), reg)
    delta = (query[None] @ coeff[:, None, :, None]).squeeze(-1)
    target = torch.stack([r["target"] for r in sample]).to(device)
    return torch.linalg.vector_norm(delta - target, dim=-1).mean(1)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    dst = Path(args.output)
    dst.mkdir(parents=True, exist_ok=True)
    items, train_ids, val_ids, shape, audit = records(args)
    query, reg = (m.to(args.device) for m in geometry(*shape))
    epochs = 2 if args.smoke else 40
    batch = 2 if args.smoke else 16
    config = dict(
        mode=args.mode,
        seed=args.seed,
        epochs=epochs,
        batch=batch,
        lr=0.001,
        weight_decay=0.0001,
        train=train_ids,
        validation=val_ids,
        **audit,
        shape=list(shape),
        smoke=args.smoke,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
        track_code=sha256(Path(__file__).read_bytes()).hexdigest(),
        cache_code=sha256(
            Path(__file__).with_name("track_data.py").read_bytes()
        ).hexdigest(),
    )
    meta = dst / "config.json"
    if meta.exists() and json.loads(meta.read_text()) != config:
        raise ValueError("Run configuration differs")
    meta.write_text(json.dumps(config, indent=2) + "\n")
    model = TrackWeights(args.mode).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    start, best, history = 0, float("inf"), []
    latest = dst / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location=args.device, weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optim"])
        start, best, history = ck["epoch"], ck["best"], ck["history"]
    for epoch in range(start, epochs):
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, epoch]))
        order = rng.permutation(train_ids)
        total = 0.0
        for j in range(0, len(order), batch):
            ids = order[j : j + batch]
            loss = losses(model, items, ids, query, reg, args.device).mean()
            if not torch.isfinite(loss):
                raise ValueError((epoch, j, loss))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += loss.detach().item() * len(ids)
        with torch.no_grad():
            vals = torch.cat(
                [
                    losses(
                        model, items, val_ids[j : j + batch], query, reg, args.device
                    ).cpu()
                    for j in range(0, len(val_ids), batch)
                ]
            )
        err = vals.mean().item()
        history.append(
            dict(epoch=epoch + 1, train_epe=total / len(train_ids), val_epe=err)
        )
        if err < best:
            best = err
            save(
                dst / "best.pt",
                dict(
                    epoch=epoch + 1,
                    mode=args.mode,
                    model=model.state_dict(),
                    validation=err,
                ),
            )
        save(
            latest,
            dict(
                epoch=epoch + 1,
                best=best,
                model=model.state_dict(),
                optim=opt.state_dict(),
                history=history,
            ),
        )
        print(history[-1], flush=True)
        with (dst / "curve.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=history[0])
            w.writeheader()
            w.writerows(history)
        if args.stop_after_epoch == epoch + 1:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--benchmark", default="data/modern/camflow/GHOF-Cam.npy")
    p.add_argument("--mode", choices=["point", "strength"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--output", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--stop-after-epoch", type=int)
    train(p.parse_args())
