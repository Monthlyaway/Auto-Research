"""Measure paired changes under known target translations on identical source support."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def run(a):
    cfg = json.loads((a.root / "config.json").read_text())
    n = {"validation": 250, "test": 999}[cfg["split"]]
    d = pd.concat(
        pd.read_csv(p, dtype={"scene": str})
        for p in sorted(a.root.glob("*.csv"))
        if not p.name.endswith(".partial.csv")
    )
    methods = {"dense", "plane", *cfg["models"]}
    shifts = {(0, 0), *map(tuple, cfg["shifts"])}
    keys = ["scene", "frame", "subset"]
    g = d.groupby(keys)
    if (
        cfg["smoke"]
        or d.scene.nunique() != n
        or len(g) != n * 12 * 3
        or set(d.method) != methods
        or set(zip(d.dx, d.dy)) != shifts
        or g.size().ne(len(shifts) * len(methods)).any()
        or d.duplicated(keys + ["method", "dx", "dy"]).any()
        or g.points.nunique().ne(1).any()
        or d.epe.isna().ne(d.points.eq(0)).any()
    ):
        raise ValueError("Unmatched frame, shift or mask")
    if not np.isfinite(d[["epe", "equivariance_error"]].dropna()).all().all():
        raise ValueError("Nonfinite errors")
    if (
        cfg["mode"] == "cached"
        and d[d.method.isin(["dense", "plane"])].equivariance_error.max() > 1e-5
    ):
        raise ValueError("Cached candidates were not translated exactly")
    scores = (
        d.groupby(["scene", "method", "subset", "dx", "dy"])[
            ["epe", "equivariance_error"]
        ]
        .mean()
        .reset_index()
    )
    scores["shift"] = (scores.dx != 0) | (scores.dy != 0)
    a.output.mkdir(exist_ok=True, parents=True)
    scores.to_csv(
        a.output / "scene_directions.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    (a.output / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    comp = []
    for (method, subset), group in scores.groupby(["method", "subset"]):
        obs = group.groupby(["scene", "shift"])[["epe", "equivariance_error"]].mean()
        p = obs.epe.unstack().dropna()
        v = (p[True] - p[False]).to_numpy()
        draw = np.random.default_rng(23).integers(len(v), size=(5000, len(v)))
        lo, hi = np.percentile(v[draw].mean(1), [2.5, 97.5])
        comp.append(
            dict(
                method=method,
                subset=subset,
                scenes=len(p),
                original=p[False].mean(),
                translated=p[True].mean(),
                change=v.mean(),
                lo=lo,
                hi=hi,
                worse_scenes=int((v > 0).sum()),
                equivariance_error=obs.equivariance_error.unstack()
                .loc[p.index, True]
                .mean(),
            )
        )
    t = pd.DataFrame(comp)
    t.to_csv(a.output / "summary.csv", index=False)
    print(t.query('subset=="all"').round(5).to_string(index=False))
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.3), layout="constrained")
    sub = t[t.method.isin(cfg["models"])]
    sub.pivot(index="method", columns="subset", values="change").plot.barh(ax=axs[0])
    sub.pivot(index="method", columns="subset", values="equivariance_error").plot.barh(
        ax=axs[1], legend=False
    )
    for ax, label in zip(
        axs, ["Change in EPE (px)", "Deviation from shifted prediction (px)"]
    ):
        ax.set(xlabel=label, ylabel="")
        ax.axvline(0, color="0.5", lw=0.6)
    fig.savefig(a.output / "translation.png", dpi=165)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
