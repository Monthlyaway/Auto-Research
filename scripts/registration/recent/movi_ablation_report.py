"""Compare all three-seed readout ablations on the same untouched official test scenes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


def report(root, out):
    out.mkdir(parents=True, exist_ok=True)
    families = {
        "movi-learn-v1": ["spatial", "scalar"],
        "movi-channel-controls": [
            "flow_spatial",
            "flow_point",
            "appearance_spatial",
            "full_point",
        ],
        "movi-triangle": ["triangle", "triangle_scalar"],
        "movi-centered": ["centered"],
        "movi-plane-mean": ["plane_mean_triangle"],
    }
    ckpts, curves, scenes, configs = [], [], [], {}
    reference = None
    for folder, modes in families.items():
        data = (
            pd.read_csv(root / folder / "test.csv", dtype={"scene": str})
            .set_index(["scene", "subset", "method"])
            .sort_index()
        )
        base = data.xs("spatial-89", level="method")
        if reference is None:
            reference = base
        else:
            pd.testing.assert_frame_equal(base, reference, rtol=1e-6, atol=1e-7)
        for mode in modes:
            for seed in [23] if mode in ("scalar", "triangle_scalar") else [23, 47, 89]:
                name = f"{mode}-{seed}"
                path = root / folder / name
                cfg = json.loads((path / "config.json").read_text())
                c = pd.read_csv(path / "curve.csv")
                best = torch.load(
                    path / "best.pt", map_location="cpu", weights_only=True
                )
                last = torch.load(
                    path / "latest.pt", map_location="cpu", weights_only=True
                )
                steps = {int(v["step"]) for v in last["optimizer"]["state"].values()}
                if (
                    steps != {4590}
                    or list(c.epoch) != list(range(1, 31))
                    or cfg["seed"] != seed
                    or cfg["mode"] != mode
                    or cfg["train_scenes"]
                    != next(iter(configs.values()), cfg)["train_scenes"]
                    or cfg["validation_scenes"]
                    != next(iter(configs.values()), cfg)["validation_scenes"]
                    or best["epoch"] != int(c.loc[c.val_epe.idxmin(), "epoch"])
                    or not np.isclose(c.val_epe.min(), best["val_epe"])
                ):
                    raise ValueError(name)
                configs[name] = cfg
                ckpts.append(
                    dict(
                        method=name,
                        mode=mode,
                        seed=seed,
                        parameters=cfg["parameters"],
                        optimizer_steps=4590,
                        best_epoch=best["epoch"],
                        val_epe=best["val_epe"],
                        train_val_seconds=c.train_validation_seconds.sum(),
                        best_sha256=sha256((path / "best.pt").read_bytes()).hexdigest(),
                        latest_sha256=sha256(
                            (path / "latest.pt").read_bytes()
                        ).hexdigest(),
                    )
                )
                curves.append(c.assign(method=name))
                m = data.xs(name, level="method")
                if (
                    m.index.has_duplicates
                    or not m.index.equals(reference.index)
                    or not m.pairs.equals(reference.pairs)
                    or len(m) != 999 * 3
                    or not np.isfinite(m.epe[m.pairs > 0]).all()
                    or not m.xs("all", level="subset").pairs.eq(12).all()
                ):
                    raise ValueError((name, "test support"))
                scenes.append(m.reset_index().assign(method=name))
    checkpoints = pd.DataFrame(ckpts)
    selected = (
        checkpoints.loc[checkpoints.groupby("mode").val_epe.idxmin()]
        .set_index("mode")
        .method.to_dict()
    )
    checkpoints["selected"] = checkpoints.method.isin(selected.values())
    checkpoints.to_csv(out / "checkpoints.csv", index=False)
    (out / "configs.json").write_text(json.dumps(configs, indent=2) + "\n")
    pd.concat(curves).to_csv(out / "curves.csv", index=False)
    scenes = pd.concat(scenes, ignore_index=True)
    scenes.to_csv(
        out / "test_scenes.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    summary = []
    for subset, s in scenes[scenes.pairs > 0].groupby("subset"):
        p = s.pivot(index="scene", columns="method", values="epe")
        if not np.isfinite(p).all().all():
            raise ValueError(subset)
        draw = np.random.default_rng(2309).integers(len(p), size=(5000, len(p)))
        for method in p:
            delta = (p[method] - p[selected["spatial"]]).to_numpy()
            lo, hi = np.quantile(delta[draw].mean(1), [0.025, 0.975])
            summary.append(
                dict(
                    subset=subset,
                    method=method,
                    selected=method in selected.values(),
                    scenes=len(delta),
                    epe=p[method].mean(),
                    base=p[selected["spatial"]].mean(),
                    change=delta.mean(),
                    lo=lo,
                    hi=hi,
                    wins=(delta < 0).sum(),
                )
            )
    summ = pd.DataFrame(summary)
    summ.to_csv(out / "summary.csv", index=False)
    print(summ.query('selected and subset=="all"').round(5).to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for mode, name in selected.items():
        c = next(a for a in curves if a.method.iloc[0] == name)
        axes[0].plot(c.epoch, c.val_epe, label=mode)
    axes[0].set(xlabel="Training epoch", ylabel="Validation camera EPE (px)")
    v = (
        summ.query('selected and subset=="all"')
        .set_index("method")
        .loc[list(selected.values())]
        .sort_values("change")
    )
    axes[1].errorbar(
        v.change,
        range(len(v)),
        xerr=np.stack([v.change - v.lo, v.hi - v.change]),
        fmt="o",
        capsize=2,
    )
    axes[1].set(
        yticks=range(len(v)),
        yticklabels=v.index,
        xlabel="Test EPE minus spatial-89 (px)",
    )
    axes[1].axvline(0, color=".55", linewidth=0.7)
    axes[0].legend(fontsize=7, ncol=2, frameon=False)
    fig.savefig(out / "ablation.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report(a.root, a.output)
