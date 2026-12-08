"""Compare frozen gyro-trained checkpoints on the full and scene-screened GHOF benchmark."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ghof_final_report import paired_summary


def build(args):
    base = pd.read_csv(args.release)
    base["method"] = base.method.map(
        {"released": "released", "tracks": "frozen_tracks"}
    )
    flow = pd.read_csv(args.flow)
    flow = flow[flow.method.isin(["sea_native", "sea_native_plane"])]
    tables = [base, flow]
    if args.weights:
        weights = pd.read_csv(args.weights)
        weights["method"] = weights.method.replace({"released": "solver_released"})
        expected = {
            "solver_released",
            "uniform",
            "rank",
            "reverse_rank",
            "strength-23",
            *[f"point-{s}" for s in (23, 47, 89)],
        }
        if set(weights.method) != expected:
            raise ValueError(set(weights.method))
        tables.append(weights)
    if args.finetune:
        adapted = pd.read_csv(args.finetune)
        adapted["method"] = adapted.method.map(
            {"released": "finetuned", "tracks": "finetuned_tracks"}
        )
        tables.append(adapted)
    full = pd.concat(tables, ignore_index=True)
    meta = pd.read_csv("results/ghof_scene_overlap.csv").set_index("sample")
    if full.duplicated(["sample", "method"]).any() or full.method.isna().any():
        raise ValueError("Invalid prediction rows")
    for method, sub in full.groupby("method"):
        if set(sub["sample"]) != set(range(254)) or not np.array_equal(
            sub.category, meta.loc[sub["sample"], "category"]
        ):
            raise ValueError(method)
    rows = []
    methods = set(full.method)
    for name, ids in [
        ("all", meta.index),
        ("screened", meta[meta.matched_component == 0].index),
    ]:
        if (len(ids), meta.loc[ids].component.nunique()) != (
            {"all": (254, 33), "screened": (175, 26)}[name]
        ):
            raise ValueError(name)
        for metric in ("epe", "pme"):
            vals = (
                full.pivot(index="sample", columns="method", values=metric)
                .loc[ids]
                .join(meta[["component", "category"]])
            )
            for m in sorted(methods):
                controls = ["released", "sea_native_plane"]
                if m.startswith("point-"):
                    controls += ["rank", "strength-23"]
                if m.startswith("finetuned"):
                    controls += ["frozen_tracks"]
                if m == "finetuned_tracks":
                    controls += ["finetuned"]
                for base in dict.fromkeys(controls):
                    if m == base:
                        continue
                    rows.append(
                        dict(
                            split=name,
                            metric=metric,
                            method=m,
                            comparator=base,
                            **paired_summary(vals, base, m),
                        )
                    )
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(
        pd.DataFrame(rows)
        .query("metric=='epe' and comparator=='released'")[
            ["split", "method", "value", "change", "lo", "hi"]
        ]
        .to_string(index=False)
    )


def curves(args):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), layout="constrained")
    for f in args.curves:
        x = pd.read_csv(f)
        name = f.parent.name
        axes[0].plot(x.epoch, x.train_epe, label=name)
        axes[1].plot(x.epoch, x.val_epe, label=name)
        i = x.val_epe.idxmin()
        axes[1].plot(x.loc[i, "epoch"], x.loc[i, "val_epe"], "k.", ms=4)
    for ax, heading in zip(axes, ("Training", "Validation")):
        ax.set(xlabel="Epoch", ylabel="Upper-half gyro EPE (px)", title=heading)
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(args.figure, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--release", type=Path, default=Path("results/ghof_camflow_5090.csv")
    )
    p.add_argument("--flow", type=Path, default=Path("results/ghof_generic_4090d.csv"))
    p.add_argument("--weights", type=Path)
    p.add_argument("--finetune", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--curves", nargs="+", type=Path)
    p.add_argument("--figure", type=Path)
    args = p.parse_args()
    build(args)
    if args.curves:
        curves(args)
