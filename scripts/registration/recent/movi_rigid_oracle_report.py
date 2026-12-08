"""Score the RGB warping rule and target-aware dense/rigid choices on MOVi-E."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def report(root, output):
    files = sorted(root.glob("*-of-00064.csv"))
    if len(files) != 64:
        raise ValueError("Incomplete validation")
    d = pd.concat(pd.read_csv(p, dtype={"scene": str}) for p in files)
    expected = {
        "dense",
        "rigid",
        "photo_choice",
        "instance_choice",
        "point_choice",
        "continuous_choice",
        "tossed_mask_choice",
    }
    keys = ["scene", "frame", "target"]
    if (
        set(d.method) != expected
        or d.duplicated(keys + ["method"]).any()
        or d.scene.nunique() != 250
        or len(d) != 250 * 12 * len(expected)
        or not d.target.eq(d.frame + 1).all()
    ):
        raise ValueError("Incomplete paired frame predictions")
    ref = (
        pd.read_csv("results/movi_depth_validation/pairs.csv.gz", dtype={"scene": str})
        .query('method=="da3_sea_pnp"')
        .set_index(keys)
        .sort_index()
    )
    replay = d[d.method == "rigid"].set_index(keys).sort_index()
    if not ref.index.equals(replay.index) or not np.allclose(
        ref.all_epe, replay.all_epe, atol=1e-4, rtol=1e-4
    ):
        raise ValueError("Rigid fit replay differs")
    output.mkdir(exist_ok=True, parents=True)
    d.to_csv(
        output / "pairs.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    rows = []
    for subset in ["all", "moving", "background", "static"]:
        if d.groupby(keys)[subset + "_points"].nunique().ne(1).any():
            raise ValueError(subset)
        point = d.pivot(index=keys, columns="method", values=subset + "_epe")
        if point.isna().any(axis=1).ne(point.isna().all(axis=1)).any():
            raise ValueError("Unpaired mask")
        point = point.dropna()
        for better, worse in [
            ("continuous_choice", "point_choice"),
            ("point_choice", "instance_choice"),
        ]:
            if point[better].gt(point[worse] + 1e-6).any():
                raise ValueError((subset, better, worse))
        scores = point.groupby(level="scene").mean()
        draw = np.random.default_rng(2309).integers(
            len(scores), size=(5000, len(scores))
        )
        for method in scores:
            delta = (scores[method] - scores.rigid).to_numpy()
            lo, hi = np.percentile(delta[draw].mean(1), [2.5, 97.5])
            rows.append(
                dict(
                    subset=subset,
                    method=method,
                    scenes=len(scores),
                    pairs=len(point),
                    epe=scores[method].mean(),
                    change=delta.mean(),
                    lo=lo,
                    hi=hi,
                    wins=(delta < 0).sum(),
                )
            )
    t = pd.DataFrame(rows)
    t.to_csv(output / "comparisons.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 3.3), layout="constrained")
    s = (
        t.query('subset=="all"')
        .set_index("method")
        .loc[
            [
                "dense",
                "photo_choice",
                "rigid",
                "tossed_mask_choice",
                "instance_choice",
                "point_choice",
                "continuous_choice",
            ]
        ]
    )
    ax.barh(
        [
            "Dense SEA",
            "Photometric choice",
            "DA3 / SEA pose",
            "Tossed-mask choice",
            "Instance oracle",
            "Pixel oracle",
            "Continuous oracle",
        ],
        s.epe,
        color=["#526f85"] * 3 + ["#a76d37"] * 4,
    )
    ax.invert_yaxis()
    ax.set(xlabel="Validation camera-displacement EPE (px)")
    fig.savefig(output / "choices.png", dpi=170)
    print(t.query('subset=="all"').round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    report(a.root, a.output)
