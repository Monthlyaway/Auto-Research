"""Compare a learned blend with global blending and default solvers on held-out scenes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


def summarize(args):
    configs = {}
    weights = {}
    curves = []
    ck = {}
    for p in sorted(args.runs.glob("*/best.pt")):
        name = p.parent.name
        cfg = json.loads((p.parent / "config.json").read_text())
        if cfg["smoke"] or cfg["epochs"] != 30:
            raise ValueError(p)
        x = pd.read_csv(p.parent / "curve.csv")
        if not np.array_equal(x.epoch, np.arange(1, 31)):
            raise ValueError(name)
        b = torch.load(p, map_location="cpu", weights_only=True)
        if not np.isclose(x.val_epe.min(), b["val_epe"]):
            raise ValueError(p)
        latest = torch.load(
            p.parent / "latest.pt", map_location="cpu", weights_only=True
        )
        optsteps = {int(v["step"]) for v in latest["optimizer"]["state"].values()}
        expected = int(30 * np.ceil(12 * len(cfg["train_scenes"]) / cfg["batch"]))
        if (
            optsteps != {expected}
            or len(latest["history"]) != 30
            or latest["best"] != b["val_epe"]
        ):
            raise ValueError(("Incomplete optimizer checkpoint", name, optsteps))
        configs[name] = cfg
        weights[name] = b["val_epe"]
        ck[name] = dict(
            epoch=b["epoch"],
            val_epe=b["val_epe"],
            parameters=cfg["parameters"],
            train_scenes=len(cfg["train_scenes"]),
            validation_scenes=len(cfg["validation_scenes"]),
            sha256=sha256(p.read_bytes()).hexdigest(),
            latest_sha256=sha256((p.parent / "latest.pt").read_bytes()).hexdigest(),
            optimizer_step=int(next(iter(optsteps))),
            gpu=cfg["gpu"],
            train_validation_seconds=float(x.train_validation_seconds.sum()),
            optimizer_updates=int(
                30 * np.ceil(12 * len(cfg["train_scenes"]) / cfg["batch"])
            ),
        )
        curves.append(x.assign(model=name))
    models = {"spatial-23", "spatial-47", "spatial-89", "scalar-23"}
    if set(weights) != models:
        raise ValueError("Incomplete training runs")
    selected = min((n for n in weights if n.startswith("spatial")), key=weights.get)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "configs.json").write_text(json.dumps(configs, indent=2) + "\n")
    table = pd.concat(curves, ignore_index=True)
    table.to_csv(args.output / "curves.csv", index=False)
    (args.output / "checkpoints.json").write_text(
        json.dumps(dict(selected=selected, runs=ck), indent=2) + "\n"
    )
    fig, axs = plt.subplots(1, 2, figsize=(8.3, 3.4), layout="constrained")
    for ax, col in zip(axs, ["train_epe", "val_epe"]):
        for name, s in table.groupby("model"):
            ax.plot(s.epoch, s[col], label=name)
        ax.set(xlabel="Epoch", ylabel=col.replace("_", " ").capitalize() + " (px)")
        ax.grid(axis="y", alpha=0.2)
    axs[0].legend(frameon=False)
    fig.savefig(args.output / "curves.png", dpi=180)
    if args.training_only:
        return
    d = pd.read_csv(args.runs / "test.csv", dtype={"scene": str})
    required = models | {"dense", "plane", "half_blend", "exact_train_scalar"}
    if (
        set(d.method) != required
        or d.scene.nunique() != 999
        or len(d) != 999 * 3 * len(required)
    ):
        raise ValueError("Incomplete held-out test")
    rows = []
    for subset, x in d.groupby("subset"):
        scores = x.pivot(index="scene", columns="method", values="epe")
        counts = x.pivot(index="scene", columns="method", values="pairs")
        if not counts.eq(counts["dense"], axis=0).all().all() or (
            subset == "all" and not counts.eq(12).all().all()
        ):
            raise ValueError("Unpaired frame counts")
        scores = scores[counts["dense"] > 0]
        if not np.isfinite(scores).all().all():
            raise ValueError("Nonfinite errors")
        rng = np.random.default_rng(20261209)
        draws = rng.integers(len(scores), size=(5000, len(scores)))
        for model in weights:
            for baseline in [
                "dense",
                "plane",
                "half_blend",
                "scalar-23",
                "exact_train_scalar",
            ]:
                if baseline == model:
                    continue
                delta = (scores[model] - scores[baseline]).to_numpy()
                lo, hi = np.percentile(delta[draws].mean(1), [2.5, 97.5])
                rows.append(
                    dict(
                        subset=subset,
                        scenes=len(scores),
                        model=model,
                        displayed=(model == selected),
                        comparator=baseline,
                        base=scores[baseline].mean(),
                        value=scores[model].mean(),
                        change=delta.mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    pd.DataFrame(rows).to_csv(args.output / "test_summary.csv", index=False)
    d.to_csv(
        args.output / "test_scenes.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("outputs/movi-learn-v1"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--training-only", action="store_true")
    summarize(p.parse_args())
