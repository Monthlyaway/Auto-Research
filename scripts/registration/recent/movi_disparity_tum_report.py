"""Verify the three supervised runs and measure transfer on matched captured RGB-D pairs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from tum import SPLITS


def report(root, out):
    out.mkdir(exist_ok=True, parents=True)
    configs, checkpoints, curves = {}, [], []
    original = json.loads(Path("results/movi_ablations/configs.json").read_text())[
        "triangle-89"
    ]
    for seed in (23, 47, 89):
        name = f"disparity-{seed}"
        folder = root / name
        cfg = json.loads((folder / "config.json").read_text())
        for key in [
            "epochs",
            "batch",
            "lr",
            "weight_decay",
            "train_scenes",
            "validation_scenes",
            "parameters",
            "mode",
        ]:
            if cfg[key] != original[key]:
                raise ValueError((name, key))
        c = pd.read_csv(folder / "curve.csv")
        latest = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
        best = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        if (
            cfg["smoke"]
            or cfg["seed"] != seed
            or list(c.epoch) != list(range(1, 31))
            or not np.isfinite(c).all().all()
            or len(latest["history"]) != 30
            or best["epoch"] != c.loc[c.val_epe.idxmin(), "epoch"]
            or not np.isclose(best["val_epe"], c.val_epe.min())
            or {int(x["step"]) for x in latest["optimizer"]["state"].values()} != {4590}
        ):
            raise ValueError(name)
        configs[name] = cfg
        checkpoints.append(
            dict(
                method=name,
                seed=seed,
                best_epoch=best["epoch"],
                val_epe=best["val_epe"],
                updates=4590,
                seconds=c.train_validation_seconds.sum(),
                best_sha256=sha256((folder / "best.pt").read_bytes()).hexdigest(),
                latest_sha256=sha256((folder / "latest.pt").read_bytes()).hexdigest(),
            )
        )
        curves.append(c.assign(method=name))
    ck = pd.DataFrame(checkpoints)
    selected = ck.loc[ck.val_epe.idxmin(), "method"]
    if selected != (root / "selected.txt").read_text().strip():
        raise ValueError("Wrong validation selection")
    ck["selected"] = ck.method == selected
    ck.to_csv(out / "checkpoints.csv", index=False)
    (out / "configs.json").write_text(json.dumps(configs, indent=2) + "\n")
    history = pd.concat(curves)
    history.to_csv(out / "curves.csv", index=False)
    pairs, tables, effects = [], [], []
    keys = ["sequence", "source", "target"]
    for split, n in [("test", 2313), ("control", 345)]:
        df = pd.concat(
            pd.read_csv(root / ("tum-" + split) / (seq + ".csv"))
            for seq in SPLITS[split]
        )
        p = df.pivot(index=keys, columns="method", values="epe")
        prior = (
            pd.read_csv(f"results/tum_relative_depth_{split}/pairs_4090d.csv.gz")
            .query('method=="sea_pred"')
            .set_index(keys)
            .sort_index()
        )
        if (
            set(p) != {selected, "disparity"}
            or not p.index.equals(prior.index)
            or len(p) != n
            or not np.isfinite(p).all().all()
            or df.groupby(keys)[
                ["points", "visible_points", "source_time", "target_time"]
            ]
            .nunique()
            .ne(1)
            .any()
            .any()
        ):
            raise ValueError(split)
        ref = df.query('method=="disparity"').set_index(keys).sort_index()
        for col in ["points", "visible_points", "source_time", "target_time"]:
            np.testing.assert_allclose(ref[col], prior[col], rtol=0, atol=1e-8)
        np.testing.assert_allclose(p.disparity, prior.epe, rtol=1e-4, atol=2e-5)
        alt = (
            pd.read_csv("results/movi_variants_tum/pairs_5090.csv.gz")
            .query('split==@split and method in ["spatial-89","triangle-89"]')
            .pivot(index=keys, columns="method", values="epe")
        )
        others = (
            pd.read_csv(f"results/tum_confirm_{split}/pair_predictions.csv.gz")
            .query('gap==3 and method in ["da3_sea_pnp","camflow","sea_native_plane"]')
            .pivot(index=keys, columns="method", values="epe")
        )
        if not p.index.equals(alt.index) or not p.index.equals(others.index):
            raise ValueError((split, "unmatched comparators"))
        s = p.join(alt).join(others).groupby(level="sequence").mean()
        tables.append(s.reset_index().assign(split=split))
        pairs.append(df.assign(split=split))
        draw = np.random.default_rng(2309).integers(len(s), size=(5000, len(s)))
        for comp in s.columns.drop(selected):
            delta = (s[selected] - s[comp]).to_numpy()
            lo, hi = np.quantile(delta[draw].mean(1), [0.025, 0.975])
            effects.append(
                dict(
                    split=split,
                    method=selected,
                    comparator=comp,
                    sequences=len(s),
                    pairs=n,
                    epe=s[selected].mean(),
                    base=s[comp].mean(),
                    change=delta.mean(),
                    lo=lo,
                    hi=hi,
                    wins=(delta < 0).sum(),
                    median_ms=df.loc[df.method == selected, "ms"].median(),
                )
            )
    pd.concat(pairs).to_csv(
        out / "pairs_4090d.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    scores = pd.concat(tables)
    scores.to_csv(out / "sequences.csv", index=False)
    effects = pd.DataFrame(effects)
    effects.to_csv(out / "summary.csv", index=False)
    print(
        effects.query('comparator in ["disparity","spatial-89","da3_sea_pnp"]')
        .round(4)
        .to_string(index=False)
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    for name, q in history.groupby("method"):
        axes[0].plot(q.epoch, q.val_epe, label=name)
    axes[0].legend(frameon=False)
    axes[0].set(xlabel="Training epoch", ylabel="MOVi-E validation camera EPE (px)")
    for split, g in scores.groupby("split"):
        axes[1].scatter(g.disparity, g[selected], label=split)
    limits = [0, 1.05 * scores[[selected, "disparity"]].max().max()]
    axes[1].plot(limits, limits, color=".6", lw=0.8)
    axes[1].legend(frameon=False)
    axes[1].set(
        xlim=limits,
        ylim=limits,
        xlabel="Disparity fit EPE (px)",
        ylabel="Learned readout EPE (px)",
    )
    fig.savefig(out / "transfer.png", dpi=160)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs/movi-disparity-models"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report(a.root, a.output)
