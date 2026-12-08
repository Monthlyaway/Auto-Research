"""Audit shared-input relative pose estimators on the full TUM development set."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tum import SPLITS

KEYS = ["sequence", "source", "target"]
SUPPORT = ["source_time", "target_time", "points", "visible_points"]


def report(root, out):
    prior = (
        pd.read_csv("results/tum_relative_depth_dev/pairs_4090d.csv.gz")
        .query('method=="sea_pred"')
        .set_index(KEYS)
        .sort_index()
    )
    frames = []
    cfg = {}
    for solver, size in [
        ("reposed", "large"),
        ("madpose", "large"),
        ("madpose", "small"),
    ]:
        folder = root / f"{solver}-{size}-dev"
        cache = root / f"madpose-input-{size}-dev"
        cfg[solver + "-" + size] = json.loads(
            ((folder if solver == "reposed" else cache) / "config.json").read_text()
        )
        d = pd.concat(pd.read_csv(folder / (s + ".csv")) for s in SPLITS["dev"])
        want = {"sea", "lg"}
        suffixes = (
            {"scale", "shift"}
            if solver == "reposed"
            else {"pnp", "calibrated", "shared"}
        )
        if set(d.method) != {m + "_" + q for m in want for q in suffixes}:
            raise ValueError(folder)
        for method, g in d.groupby("method"):
            g = g.set_index(KEYS).sort_index()
            if (
                len(g) != 892
                or not g.index.equals(prior.index)
                or not np.isfinite(g.epe).all()
            ):
                raise ValueError((folder, method))
            np.testing.assert_allclose(g[SUPPORT], prior[SUPPORT], rtol=0, atol=1e-7)
        frames.append(d.assign(family=solver, size=size))
    d = pd.concat(frames, ignore_index=True)
    d["variant"] = d.family + "_" + d["size"] + "_" + d.method
    d["front_ms"] = d.matcher_ms + d.depth_ms
    # Input extraction and solver executions were separate timed runs.
    wide = d.pivot(index=KEYS, columns="variant", values="epe")
    wide["relative_disparity"] = prior.epe
    seq = wide.groupby(level="sequence").mean()
    draw = np.random.default_rng(2309).integers(len(seq), size=(5000, len(seq)))
    contrasts = []
    for name in wide.columns.drop("relative_disparity"):
        solver, size, matcher, kind = name.split("_")
        controls = ["relative_disparity"]
        pnp = f"madpose_{size}_{matcher}_pnp"
        if name != pnp:
            controls.append(pnp)
        if solver == "reposed":
            controls.append(f"madpose_large_{matcher}_calibrated")
        for base in controls:
            delta = (seq[name] - seq[base]).to_numpy()
            lo, hi = np.quantile(delta[draw].mean(1), [0.025, 0.975])
            contrasts.append(
                dict(
                    method=name,
                    comparator=base,
                    epe=seq[name].mean(),
                    base=seq[base].mean(),
                    change=delta.mean(),
                    lo=lo,
                    hi=hi,
                    wins=(delta < 0).sum(),
                )
            )
    stats = []
    for name, g in d.groupby("variant"):
        clean = g[g.behind == 0]
        paired = wide.loc[pd.MultiIndex.from_frame(clean[KEYS])]
        stats.append(
            dict(
                variant=name,
                pairs=len(g),
                macro_epe=seq[name].mean(),
                median_pair=g.epe.median(),
                p95=g.epe.quantile(0.95),
                max_epe=g.epe.max(),
                behind_pairs=(g.behind > 0).sum(),
                behind_points=g.behind.sum(),
                epe_gt_1000=(g.epe > 1000).sum(),
                fallbacks=g.fallback.sum(),
                median_rotation_deg=g.rotation_deg.median(),
                median_translation_axis_deg=g.translation_axis_deg.median(),
                finite_translation_angles=g.translation_axis_deg.notna().sum(),
                clean_macro=paired[name].groupby(level="sequence").mean().mean(),
                clean_disparity_macro=paired.relative_disparity.groupby(
                    level="sequence"
                )
                .mean()
                .mean(),
                median_solve_ms=g.solve_ms.median(),
                median_input_ms=g.front_ms.median(),
            )
        )
    out.mkdir(exist_ok=True, parents=True)
    stats = pd.DataFrame(stats).set_index("variant")
    stats.to_csv(out / "scores.csv")
    pd.DataFrame(contrasts).to_csv(out / "contrasts.csv", index=False)
    seq.to_csv(out / "sequences.csv")
    d.to_csv(
        out / "pairs_5090.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    (out / "configs.json").write_text(json.dumps(cfg, indent=2) + "\n")
    names = [
        "relative_disparity",
        "madpose_large_sea_pnp",
        "madpose_large_sea_calibrated",
        "reposed_large_sea_scale",
        "reposed_large_sea_shift",
    ]
    fig, ax = plt.subplots(figsize=(6.2, 3.4), layout="constrained")
    thresholds = np.geomspace(0.1, 100, 160)
    for name, label in zip(
        names,
        [
            "Relative disparity",
            "Metric PnP",
            "MADPose calibrated",
            "RePoseD scale",
            "RePoseD scale + shifts",
        ],
    ):
        ax.plot(
            thresholds,
            [
                (wide[name] <= k).groupby(level="sequence").mean().mean()
                for k in thresholds
            ],
            label=label,
        )
    ax.set(
        xscale="log",
        xlabel="Per-pair camera EPE threshold (px)",
        ylabel="Fraction of pairs, recording macro",
        ylim=(0, 1.025),
    )
    ax.legend(fontsize=8, frameon=False)
    fig.savefig(out / "error_cdf.png", dpi=166)
    print(
        stats[
            ["macro_epe", "median_pair", "behind_pairs", "fallbacks", "median_solve_ms"]
        ]
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs"))
    p.add_argument("--output", type=Path, default=Path("results/tum_pose_solvers_dev"))
    a = p.parse_args()
    report(a.root, a.output)
