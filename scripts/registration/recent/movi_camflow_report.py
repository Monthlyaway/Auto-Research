"""Verify CamFlow optimization and compare released and adapted weights on held-out scenes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


def report(root, out):
    cfg = json.loads((root / "config.json").read_text())
    hist = pd.read_csv(root / "curve.csv")
    latest = torch.load(root / "latest.pt", weights_only=True, map_location="cpu")
    best = torch.load(root / "best.pt", weights_only=True, map_location="cpu")
    val = hist.dropna(subset=["val_epe"]).copy()
    opt = {int(v["step"]) for v in latest["opt"]["state"].values() if "step" in v}
    if (
        opt != {4590}
        or latest["epoch"] != 10
        or latest["steps"] != 4590
        or latest["offset"]
        or list(hist.steps) != list(range(4591))
        or list(val.epoch) != list(range(11))
        or best["steps"] != int(val.loc[val.val_epe.idxmin(), "steps"])
        or not np.isclose(best["val_epe"], val.val_epe.min())
    ):
        raise ValueError("Incomplete training")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / "config.json", out / "config.json")
    hist.to_csv(
        out / "steps.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    val["mean_train_epe"] = (
        hist.groupby("epoch").train_epe.mean().reindex(val.epoch).to_numpy()
    )
    val.to_csv(out / "epochs.csv", index=False)
    (out / "weights.json").write_text(
        json.dumps(
            dict(
                gpu=cfg["gpu"],
                best_epoch=best["epoch"],
                best_steps=best["steps"],
                steps=latest["steps"],
                optimizer_steps=sorted(opt),
                best_sha256=sha256((root / "best.pt").read_bytes()).hexdigest(),
                latest_sha256=sha256((root / "latest.pt").read_bytes()).hexdigest(),
                sum_step_seconds=hist.step_s.sum(),
            ),
            indent=2,
        )
        + "\n"
    )
    d = pd.read_csv(root / "test.csv", dtype={"scene": str})
    if (
        len(d) != 11988
        or d.duplicated(["scene", "source"]).any()
        or not d.groupby("scene").size().eq(12).all()
        or set(d.source) != set(range(0, 24, 2))
    ):
        raise ValueError("Incomplete official test")
    names = list(d.columns[2:])
    s = d.groupby("scene")[names].mean()
    for path, methods in [
        ("results/movi_ablations/test_scenes.csv.gz", ["spatial-89", "triangle-89"]),
        ("results/movi_depth_test/scenes.csv.gz", ["da3_sea_pnp", "plane"]),
    ]:
        ref = pd.read_csv(path, dtype={"scene": str}).query('subset=="all"')
        r = ref.pivot(index="scene", columns="method", values="epe")[methods]
        if not s.index.equals(r.index):
            raise ValueError("Mismatched scene IDs")
        s = s.join(r)
    if not np.isfinite(s).all().all():
        raise ValueError("Nonfinite evaluation")
    d.to_csv(
        out / "test_pairs.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    rows = []
    for partition, group in [("official", s), ("frame_disjoint", s.drop("858"))]:
        draw = np.random.default_rng(2309).integers(len(group), size=(5000, len(group)))
        for m in group:
            change = (group[m] - group.matched_finetune).to_numpy()
            lo, hi = np.percentile(change[draw].mean(1), [2.5, 97.5])
            rows.append(
                dict(
                    partition=partition,
                    method=m,
                    scenes=len(group),
                    epe=group[m].mean(),
                    matched_epe=group.matched_finetune.mean(),
                    change_vs_matched=change.mean(),
                    lo=lo,
                    hi=hi,
                    wins=(change < 0).sum(),
                )
            )
    t = pd.DataFrame(rows)
    t.to_csv(out / "summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5), layout="constrained")
    axes[0].plot(val.epoch, val.val_epe, "o-", label="Validation")
    axes[0].plot(val.epoch, val.mean_train_epe, ".-", label="Training")
    axes[0].set(xlabel="CamFlow fine-tuning epoch", ylabel="Camera EPE (px)")
    axes[0].legend(frameon=False)
    s.mean().sort_values().plot.barh(ax=axes[1])
    axes[1].set(xlabel="Official test EPE (px)")
    fig.savefig(out / "matched.png", dpi=165)
    print(t.query('partition=="official"').round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs/movi-camflow-matched"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report(a.root, a.output)
