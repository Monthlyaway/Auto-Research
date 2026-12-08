"""Compare CamFlow's attainable loss bracket to the fixed RGB predictors."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    tables = []
    summaries = []
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for ax, tag in zip(axs, ["movi", "tum"]):
        root = args.root / ("camflow-basis-" + tag + "-full-v2")
        cfg = json.loads((root / "config.json").read_text())
        if cfg["smoke"] or cfg["dataset"] != tag:
            raise ValueError(cfg)
        d = pd.concat(
            pd.read_csv(p, dtype={"scene": str}) for p in sorted(root.glob("*.csv"))
        )
        n, scenes = (3000, 250) if tag == "movi" else (892, 4)
        if (
            len(d) != n
            or d.scene.nunique() != scenes
            or d.duplicated(["scene", "source", "target"]).any()
            or not d["rank"].eq(24).all()
        ):
            raise ValueError(tag)
        if tag == "movi":
            ref = (
                pd.read_csv(
                    "results/movi_disagreement/validation_cpu_scenes.csv.gz",
                    dtype={"scene": str},
                )
                .query('subset=="all"')
                .pivot(index="scene", columns="model", values="epe")[
                    ["spatial-89", "plane"]
                ]
            )
            ref["da3_sea_pnp"] = (
                pd.read_csv(
                    "results/movi_depth_validation/scenes.csv.gz", dtype={"scene": str}
                )
                .query('subset=="all" and method=="da3_sea_pnp"')
                .set_index("scene")
                .epe
            )
            model = "spatial-89"
        else:
            ref = (
                pd.read_csv("results/tum_dev_pairs.csv.gz")
                .query("gap==3")
                .groupby(["sequence", "method"])
                .epe.mean()
                .unstack()[["da3_sea_pnp", "camflow", "sea_native_plane"]]
            )
            model = "camflow"
        comp = (
            d.groupby("scene")[["lower", "upper", "least_squares"]]
            .mean()
            .join(ref, validate="one_to_one")
        )
        if not np.isfinite(comp).all().all():
            raise ValueError("Missing paired scenes")
        draw = np.random.default_rng(2309).integers(len(comp), size=(5000, len(comp)))
        for name in ref:
            recovery = (comp[name] - comp.upper).to_numpy()
            lo, hi = np.percentile(recovery[draw].mean(1), [2.5, 97.5])
            summaries.append(
                dict(
                    dataset=tag,
                    scenes=scenes,
                    pairs=n,
                    model=name,
                    epe=comp[name].mean(),
                    oracle_lower=comp.lower.mean(),
                    oracle_upper=comp.upper.mean(),
                    attained_reduction=recovery.mean(),
                    lo=lo,
                    hi=hi,
                    below_lower=(comp[name] < comp.lower).sum(),
                    above_upper=(comp[name] > comp.upper).sum(),
                )
            )
        tables.append(d.assign(dataset=tag))
        ax.scatter(comp.upper, comp[model], s=12, alpha=0.65)
        lim = max(comp[model].max(), comp.upper.max()) * 1.04
        ax.plot([0, lim], [0, lim], color="0.6", linewidth=1)
        ax.set(
            xlim=(0, lim),
            ylim=(0, lim),
            xlabel="Attained target-fitted EPE (px)",
            ylabel=model + " EPE (px)",
            title="MOVi-E validation" if tag == "movi" else "TUM development",
        )
        (args.output / (tag + "_config.json")).write_text(
            json.dumps(cfg, indent=2) + "\n"
        )
    fig.savefig(args.output / "subspace.png", dpi=170)
    pd.concat(tables).to_csv(
        args.output / "bounds.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    s = pd.DataFrame(summaries)
    s.to_csv(args.output / "summary.csv", index=False)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs"))
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
