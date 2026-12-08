"""Adapt camera-motion readouts with recording-held-out epoch selection."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from movi_learn import Blend, loss, save
from tum import SPLITS

FROZEN = Path("outputs/movi-disparity-models/disparity-89/best.pt")
FAMILIES = ("finetune", "scratch", "global")
SEEDS = (23, 47, 89)
KEYS = ("features", "dense", "plane", "truth", "valid")
COUNTS = {"dev": 892, "test": 2313, "control": 345}


def config(path, data):
    if path.exists() and json.loads(path.read_text()) != data:
        raise ValueError(("Config changed", path))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def load_split(root, split, smoke=False):
    folder = root / split
    meta = json.loads((folder / "config.json").read_text())
    if meta["smoke"] or meta["split"] != split or meta["sequences"] != SPLITS[split]:
        raise ValueError(folder)
    groups = []
    seen = {}
    packed = {k: [] for k in KEYS}
    all_rows = []
    for g, seq in enumerate(SPLITS[split]):
        src = folder / seq
        df = pd.read_csv(src / "pairs.csv")
        if (
            df.sequence.unique().tolist() != [seq]
            or df.duplicated(["source", "target"]).any()
        ):
            raise ValueError(seq)
        names = [f"{i}-{j}.npz" for i, j in zip(df.source, df.target)]
        hashes = json.loads((src / "fingerprints.json").read_text())
        if set(names) != set(hashes):
            raise ValueError(seq)
        for record in hashes.values():
            for digest in record:
                if digest in seen and seen[digest] != seq:
                    raise ValueError(
                        ("Shared frames across recordings", seq, seen[digest])
                    )
                seen[digest] = seq
        if smoke:
            df = df.iloc[:3]
            names = names[:3]
        for name in names:
            with np.load(src / name) as d:
                if d["fingerprint"].tolist() != hashes[name]:
                    raise ValueError(src / name)
                for k in KEYS:
                    packed[k].append(d[k])
        groups.extend([g] * len(df))
        all_rows.append(df)
    rows = pd.concat(all_rows, ignore_index=True)
    if len(rows) != (3 * len(SPLITS[split]) if smoke else COUNTS[split]):
        raise ValueError("Incomplete split")
    tensors = [torch.from_numpy(np.stack(packed.pop(k))).cuda() for k in KEYS]
    return tensors, np.array(groups), rows, seen


def initialize(family, seed):
    torch.manual_seed(seed)
    model = Blend("triangle_scalar" if family == "global" else "triangle")
    if family == "finetune":
        model.load_state_dict(
            torch.load(FROZEN, map_location="cpu", weights_only=True)["model"],
            strict=True,
        )
    return model.cuda()


def fit(out, family, seed, data, groups, holdout, epochs, stop):
    out.mkdir(parents=True, exist_ok=True)
    latest = out / "latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location="cuda", weights_only=True)
        if len(state["curve"]) == epochs:
            return state["curve"]
    else:
        state = None
    model = initialize(family, seed)
    lr = 0.0001 if family == "finetune" else 0.001
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0001)
    train = np.flatnonzero(groups != holdout)
    val = np.flatnonzero(groups == holdout)
    counts = np.bincount(groups[train], minlength=4)
    weights = np.zeros(4)
    keep = counts > 0
    weights[keep] = len(train) / (keep.sum() * counts[keep])
    weights = torch.tensor(weights[groups], dtype=torch.float32, device="cuda")
    history = []
    if state:
        model.load_state_dict(state["model"], strict=True)
        opt.load_state_dict(state["optimizer"])
        history = state["curve"]
    for epoch in range(len(history), epochs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        order = np.random.default_rng([seed, epoch]).permutation(train)
        total = 0.0
        model.train()
        for off in range(0, len(order), 24):
            ix = torch.as_tensor(order[off : off + 24], device="cuda")
            err = loss(model, [x[ix] for x in data])
            value = (err * weights[ix]).mean()
            opt.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += value.item() * len(ix)
        model.eval()
        with torch.inference_mode():
            vals = []
            for off in range(0, len(val), 24):
                ix = torch.as_tensor(val[off : off + 24], device="cuda")
                vals.append(loss(model, [x[ix] for x in data]))
            val_epe = float(torch.cat(vals).mean()) if vals else None
        end.record()
        end.synchronize()
        row = dict(
            epoch=epoch + 1,
            train_epe=total / len(order),
            val_epe=val_epe,
            device_elapsed_ms=start.elapsed_time(end),
        )
        if not np.isfinite(row["train_epe"]) or (vals and not np.isfinite(val_epe)):
            raise ValueError(row)
        history.append(row)
        save(
            latest,
            dict(model=model.state_dict(), optimizer=opt.state_dict(), curve=history),
        )
        if stop and epoch + 1 == stop:
            return history
    return history


def train(a):
    data, groups, rows, hashes = load_split(a.cache, "dev", a.smoke)
    oracle = rows.groupby("sequence")[
        ["pixel_hull", "disparity", "dense", "plane"]
    ].mean()
    if (
        not a.smoke
        and not (
            oracle.pixel_hull < oracle[["disparity", "dense", "plane"]].min(axis=1)
        ).all()
    ):
        raise ValueError("No consistent candidate headroom on development")
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    n = 2 if a.smoke else 30
    families = FAMILIES[:1] if a.smoke else FAMILIES
    seeds = SEEDS[:1] if a.smoke else SEEDS
    cfg = dict(
        source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        frozen_sha=sha256(FROZEN.read_bytes()).hexdigest(),
        cache=json.loads((a.cache / "dev/config.json").read_text()),
        training_pair_keys_sha=sha256(
            rows[["sequence", "source", "target"]].to_csv(index=False).encode()
        ).hexdigest(),
        training_frames_sha=sha256(
            json.dumps(hashes, sort_keys=True).encode()
        ).hexdigest(),
        seeds=list(seeds),
        families=list(families),
        epochs=n,
        batch=24,
        split=SPLITS["dev"],
        smoke=a.smoke,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        lr=dict(finetune=0.0001, scratch=0.001, globally_shared=0.001),
        adamw_weight_decay=0.0001,
        gradient_norm=1.0,
    )
    config(out / "config.json", cfg)
    curves = []
    for family in families:
        for seed in seeds:
            folder = out / f"{family}-{seed}"
            validation = []
            for g, seq in enumerate(SPLITS["dev"]):
                history = fit(
                    folder / seq, family, seed, data, groups, g, n, a.stop_after
                )
                if a.stop_after:
                    return
                validation.append([r["val_epe"] for r in history])
                curves.extend(
                    dict(family=family, seed=seed, holdout=seq, **r) for r in history
                )
            selected = int(np.mean(validation, axis=0).argmin()) + 1
            history = fit(
                folder / "all", family, seed, data, groups, -1, selected, None
            )
            curves.extend(
                dict(family=family, seed=seed, holdout="all", **r) for r in history
            )
            weights = torch.load(
                folder / "all/latest.pt", map_location="cpu", weights_only=True
            )["model"]
            save(
                folder / "selected.pt",
                dict(
                    mode="triangle_scalar" if family == "global" else "triangle",
                    model=weights,
                    epoch=selected,
                ),
            )
            config(
                folder / "selection.json",
                dict(
                    epoch=selected,
                    validation_macro=float(np.mean(validation, axis=0)[selected - 1]),
                ),
            )
            print(family, seed, selected, flush=True)
    pd.DataFrame(curves).to_csv(out / "curves.csv", index=False)
    config(
        out / "complete.json",
        dict(
            selected={
                f"{f}-{s}": sha256(
                    (out / f"{f}-{s}/selected.pt").read_bytes()
                ).hexdigest()
                for f in families
                for s in seeds
            }
        ),
    )


def evaluate(a):
    checkpoint_dir = a.output
    cfg = json.loads((checkpoint_dir / "config.json").read_text())
    digests = json.loads((checkpoint_dir / "complete.json").read_text())["selected"]
    if cfg["smoke"] or set(cfg["families"]) != set(FAMILIES):
        raise ValueError(checkpoint_dir)
    data, _, rows, hashes = load_split(a.cache, a.evaluate)
    train = {
        h
        for seq in SPLITS["dev"]
        for hs in json.loads(
            (a.cache / "dev" / seq / "fingerprints.json").read_text()
        ).values()
        for h in hs
    }
    if train.intersection(hashes):
        raise ValueError("Shared frames across fitting and evaluation")
    records = []
    nets = {}
    for family in FAMILIES:
        nets[family] = []
        for seed in SEEDS:
            key = f"{family}-{seed}"
            path = checkpoint_dir / key / "selected.pt"
            if sha256(path.read_bytes()).hexdigest() != digests[key]:
                raise ValueError(key)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            model = Blend(saved["mode"])
            model.load_state_dict(saved["model"], strict=True)
            nets[family].append(model.eval().cuda())
    for off in range(0, len(rows), 24):
        x, d, p, t, v = [k[off : off + 24] for k in data]
        for family, models in nets.items():
            fields = [m(x, d, p) for m in models]
            avg = torch.stack(fields).mean(0)
            for label, f in zip([str(s) for s in SEEDS] + ["ensemble"], fields + [avg]):
                e = (f - t).norm(dim=1)
                score = (e * v).sum((1, 2)) / v.sum((1, 2))
                if not torch.isfinite(score).all():
                    raise ValueError((family, off))
                batch = rows.iloc[off : off + len(x)][
                    [
                        "sequence",
                        "source",
                        "target",
                        "points",
                        "disparity",
                        "synthetic",
                        "pixel_hull",
                    ]
                ].copy()
                batch["method"] = family + "-" + label
                batch["epe"] = score.cpu().numpy()
                records.append(batch)
    output = checkpoint_dir / (a.evaluate + ".csv")
    tmp = output.with_suffix(".partial.csv")
    pd.concat(records).to_csv(tmp, index=False)
    tmp.replace(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("outputs/tum-disparity-cache"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--stop-after", type=int)
    p.add_argument("--evaluate", choices=["test", "control"])
    a = p.parse_args()
    torch.set_num_threads(3)
    if a.evaluate:
        with torch.inference_mode():
            evaluate(a)
    else:
        train(a)
