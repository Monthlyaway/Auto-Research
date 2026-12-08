"""Aggregate oracle and observation-only epipolar choices over matched camera targets."""

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def run(a):
    files = sorted(a.root.glob("*-of-00064.csv"))
    if len(files) != 64:
        raise ValueError("Incomplete validation shards")
    d = pd.concat(pd.read_csv(p, dtype={"scene": str}) for p in files)
    keys = ["scene", "frame", "target"]
    expected = {
        f"{src}_{mode}"
        for src in ["pose", "rgb"]
        for mode in ["project", "gate", "soft"]
    }
    g = d.groupby(keys)
    if (
        set(d.method) != expected
        or d.duplicated(keys + ["method"]).any()
        or len(g) != 3000
        or g.size().ne(6).any()
        or d.scene.nunique() != 250
        or not d.target.eq(d.frame + 1).all()
    ):
        raise ValueError("Unpaired rows")
    base = pd.read_csv(
        "results/movi_disagreement/validation_cpu_scenes.csv.gz", dtype={"scene": str}
    )
    rows = []
    by_subset = {}
    for subset in ["all", "moving", "background"]:
        k = subset + "_epe"
        count = subset + "_points"
        if g[count].nunique().ne(1).any() or d[k].isna().ne(d[count].eq(0)).any():
            raise ValueError(subset)
        scores = d.groupby(["scene", "method"])[k].mean().unstack()
        b = base.query("subset==@subset").pivot(
            index="scene", columns="model", values="epe"
        )
        scores = scores.join(b[["dense", "plane", "spatial-89"]], validate="one_to_one")
        if not np.isfinite(scores).all().all():
            raise ValueError(subset)
        by_subset[subset] = scores.mean()
        draw = np.random.default_rng(2309).integers(
            len(scores), size=(5000, len(scores))
        )
        for m in sorted(expected):
            for ref in ["plane", "spatial-89", "pose_" + m.split("_")[1]]:
                delta = (scores[m] - scores[ref]).to_numpy()
                lo, hi = np.percentile(delta[draw].mean(1), [2.5, 97.5])
                rows.append(
                    dict(
                        subset=subset,
                        method=m,
                        comparator=ref,
                        scenes=len(scores),
                        epe=scores[m].mean(),
                        base_epe=scores[ref].mean(),
                        change=delta.mean(),
                        lo=lo,
                        hi=hi,
                        wins=(delta < 0).sum(),
                    )
                )
    a.output.mkdir(parents=True, exist_ok=True)
    d.to_csv(
        a.output / "pairs.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    config = json.loads((a.root / "config.json").read_text())
    config["rgb_fit_median_ms"] = float(d.fit_ms.median())
    config["all_lines_undefined_pairs"] = int(
        ((d.method == "rgb_gate") & (d.undefined_lines == 4096)).sum()
    )
    (a.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    t = pd.DataFrame(rows)
    t.to_csv(a.output / "comparisons.csv", index=False)
    print(
        t.query('subset=="all" and comparator=="spatial-89"')
        .round(5)
        .to_string(index=False)
    )
    fig, axs = plt.subplots(1, 3, figsize=(9.5, 3.5), layout="constrained")
    labels = [
        "RGB projection",
        "Pose projection",
        "RGB gate",
        "Pose gate",
        "Learned spatial",
    ]
    for ax, (s, mean) in zip(axs, by_subset.items()):
        ax.barh(
            np.arange(5),
            mean[
                ["rgb_project", "pose_project", "rgb_gate", "pose_gate", "spatial-89"]
            ],
            color=["#607f91", "#bd754e", "#607f91", "#bd754e", "#4a655c"],
        )
        ax.set_yticks(np.arange(5), labels if s == "all" else [""] * 5)
        ax.invert_yaxis()
        ax.set(
            xlabel="Camera EPE (px)",
            title={"all": "All", "moving": "Tossed", "background": "Background"}[s],
        )
    fig.savefig(a.output / "epipolar.png", dpi=170)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
