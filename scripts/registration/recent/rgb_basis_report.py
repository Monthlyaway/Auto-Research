"""Pair the observation-only CamFlow fits with oracle errors or fixed held-out baselines."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def run(a):
    comp = []
    rows = []
    stats = []
    for tag in ["movi", "tum"] if a.split == "dev" else ["tum"]:
        keys = ["scene", "source", "target"]
        n = {"movi": 3000, "tum": {"dev": 892, "test": 2313, "control": 345}[a.split]}[
            tag
        ]
        fs = sorted((a.root / f"rgb-basis-{tag}-{a.split}").glob("*.csv"))
        if any("partial" in p.name for p in fs):
            raise ValueError("Incomplete predictions")
        d = pd.concat(pd.read_csv(p, dtype={"scene": str}) for p in fs)
        gr = d.groupby(keys)
        if (
            len(gr) != n
            or gr.size().ne(4).any()
            or gr.points.nunique().ne(1).any()
            or d.duplicated(keys + ["method"]).any()
        ):
            raise ValueError(tag)
        s = d.pivot(index=keys, columns="method", values="epe")
        rows.append(d.assign(dataset=tag))
        if a.split == "dev":
            o = (
                pd.read_csv("results/camflow_basis/bounds.csv.gz", dtype={"scene": str})
                .query("dataset==@tag")
                .set_index(keys)
            )
            s = s.join(o[["upper", "lower"]], validate="one_to_one")
        if tag == "tum":
            path = (
                "results/tum_dev_pairs.csv.gz"
                if a.split == "dev"
                else f"results/tum_confirm_{a.split}/pair_predictions.csv.gz"
            )
            ref = (
                pd.read_csv(path)
                .query("gap==3")
                .rename(columns={"sequence": "scene"})
                .pivot(index=keys, columns="method", values="epe")
            )
            s = s.join(ref[["camflow", "da3_sea_pnp"]], validate="one_to_one")
        scores = s.groupby(level="scene").mean()
        if tag == "movi":
            ref = (
                pd.read_csv(
                    "results/movi_disagreement/validation_cpu_scenes.csv.gz",
                    dtype={"scene": str},
                )
                .query('model=="spatial-89" and subset=="all"')
                .set_index("scene")
            )
            scores["spatial-89"] = ref.epe
        if s.isna().any().any() or not np.isfinite(scores).all().all():
            raise ValueError(tag)
        comp.append(scores.reset_index().assign(dataset=tag))
        draw = np.random.default_rng(2309).integers(
            len(scores), size=(5000, len(scores))
        )
        for method in ("camflow_8_fit", "camflow_24_fit"):
            for baseline in scores:
                if baseline == method:
                    continue
                d = (scores[method] - scores[baseline]).to_numpy()
                lo, hi = np.percentile(d[draw].mean(1), [2.5, 97.5])
                stats.append(
                    dict(
                        dataset=tag,
                        split=a.split,
                        pairs=n,
                        scenes=len(scores),
                        method=method,
                        comparator=baseline,
                        epe=scores[method].mean(),
                        base=scores[baseline].mean(),
                        change=d.mean(),
                        lo=lo,
                        hi=hi,
                        wins=(d < 0).sum(),
                    )
                )
    a.output.mkdir(exist_ok=True, parents=True)
    t = pd.DataFrame(stats)
    t.to_csv(a.output / "summary.csv", index=False)
    pd.concat(rows).to_csv(
        a.output / "pairs.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    c = pd.concat(comp, ignore_index=True)
    c.to_csv(a.output / "scenes.csv", index=False)
    print(
        t.query('comparator=="plane" or comparator=="da3_sea_pnp"')
        .round(4)
        .to_string(index=False)
    )
    fig, axs = plt.subplots(
        1,
        len(comp),
        figsize=(4.6 * len(comp), 3.5),
        squeeze=False,
        layout="constrained",
    )
    for ax, (tag, h) in zip(axs.ravel(), c.groupby("dataset", sort=False)):
        ax.scatter(h.plane, h.camflow_24_fit, s=16, alpha=0.75)
        lim = max(h.plane.max(), h.camflow_24_fit.max()) * 1.03
        ax.plot([0, lim], [0, lim], c="0.6")
        ax.set(
            xlabel="SEA homography EPE (px)",
            ylabel="24-basis SEA fit EPE (px)",
            title=tag.upper() + " " + a.split,
            xlim=(0, lim),
            ylim=(0, lim),
        )
    fig.savefig(a.output / "basis_fit.png", dpi=170)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs"))
    p.add_argument("--split", choices=["dev", "test", "control"], default="dev")
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
