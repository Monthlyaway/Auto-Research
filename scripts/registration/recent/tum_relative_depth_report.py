"""Check all relative-disparity fits against identical archived TUM scoring pairs."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tum import SPLITS


def report(split, out):
    src = Path("outputs") / ("tum-relative-depth-" + split)
    data = pd.concat(pd.read_csv(src / (seq + ".csv")) for seq in SPLITS[split])
    orig = pd.read_csv(
        "results/tum_dev_pairs.csv.gz"
        if split == "dev"
        else f"results/tum_confirm_{split}/pair_predictions.csv.gz"
    ).query("gap==3")
    keys = ["sequence", "source", "target"]
    meta = ["source_time", "target_time", "points", "visible_points"]
    s = data.pivot(index=keys, columns="method", values="epe")
    if (
        len(s) != {"dev": 892, "test": 2313, "control": 345}[split]
        or not np.isfinite(s).all().all()
        or s.shape[1] != 10
        or data.groupby(keys)[meta].nunique().ne(1).any().any()
    ):
        raise ValueError("Incomplete matched scores")
    ref = orig.pivot(index=keys, columns="method", values="epe")
    if not s.index.equals(ref.index):
        raise ValueError("Mismatched reference set")
    np.testing.assert_allclose(
        orig[orig.method == "sea_native_plane"].set_index(keys).sort_index()[meta],
        data[data.method == "sea_plane"].set_index(keys).sort_index()[meta],
        atol=1e-8,
        rtol=0,
    )
    # The two SEA forward paths use the same weights, but are separate hardware runs.
    scores = (
        s.join(
            ref[["da3_sea_pnp", "sea_native_plane", "sea_native_sensor_pnp", "camflow"]]
        )
        .groupby(level="sequence")
        .mean()
    )
    draw = np.random.default_rng(2309).integers(len(scores), size=(5000, len(scores)))
    rows = []
    for method, comparators in {
        "sea_pred": [
            "sea_flat",
            "sea_shuffle",
            "sea_plane",
            "da3_sea_pnp",
            "camflow",
            "sea_sensor_invz",
        ],
        "sea_sensor_invz": ["sea_sensor_flat", "sea_native_sensor_pnp"],
        "label_pred": ["label_flat", "label_shuffle", "label_invz"],
    }.items():
        for cmp in comparators:
            v = (scores[method] - scores[cmp]).to_numpy()
            lo, hi = np.percentile(v[draw].mean(1), [2.5, 97.5])
            rows.append(
                dict(
                    split=split,
                    method=method,
                    comparator=cmp,
                    pairs=len(s),
                    sequences=len(v),
                    epe=scores[method].mean(),
                    base=scores[cmp].mean(),
                    change=v.mean(),
                    lo=lo,
                    hi=hi,
                    wins=(v < 0).sum(),
                )
            )
    out.mkdir(parents=True, exist_ok=True)
    stats = pd.DataFrame(rows)
    stats.to_csv(out / "summary.csv", index=False)
    scores.to_csv(out / "sequences.csv")
    data.to_csv(
        out / "pairs_4090d.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    fig, ax = plt.subplots(figsize=(7.8, 3.5), layout="constrained")
    v = scores[["sea_pred", "sea_flat", "da3_sea_pnp"]].rename(
        columns={
            "sea_pred": "Relative disparity",
            "sea_flat": "Matched flat fit",
            "da3_sea_pnp": "DA3/SEA",
        }
    )
    v.plot.barh(ax=ax)
    ax.set(xlabel="Three-frame camera EPE (px)", ylabel="")
    ax.legend(frameon=False)
    fig.savefig(out / "relative_depth.png", dpi=160)
    print(stats.round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report(a.split, a.output)
