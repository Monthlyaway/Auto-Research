"""Distinguish representational headroom from observed-coefficient fitting."""

import argparse
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tum import SPLITS


def report(root, out):
    cfg = json.loads((root / "config.json").read_text())
    split = cfg["split"]
    d = pd.concat(pd.read_csv(root / (n + ".csv")) for n in SPLITS[split])
    keys = ["sequence", "source", "target"]
    w = d.pivot(index=keys, columns="method", values="epe")
    if (
        len(w) != {"dev": 892, "test": 2313, "control": 345}[split]
        or not np.isfinite(w).all().all()
    ):
        raise ValueError(len(w))
    for label in ["oracle_lower", "oracle_upper"]:
        val = d[d.method != "inverse_metric_projective"].pivot(
            index=keys, columns="method", values=label
        )
        if not w.index.equals(val.index) or not np.isfinite(val).all().all():
            raise ValueError(label)
        w = w.join(val.add_suffix("_" + label))
    for name in ["fixed8", "sharp", "pyramid"]:
        if (w[name + "_oracle_lower"] > w[name + "_oracle_upper"] + 1e-8).any():
            raise ValueError(name)
    if (w.pyramid_oracle_lower > w.sharp_oracle_upper + 1e-8).any() or (
        w.sharp_oracle_lower > w.fixed8_oracle_upper + 1e-8
    ).any():
        raise ValueError("Nested subspace bounds violated")
    prior = (
        pd.read_csv(f"results/tum_relative_depth_{split}/pairs_4090d.csv.gz")
        .query('method=="sea_pred"')
        .set_index(keys)
        .sort_index()
    )
    if not w.index.equals(prior.index):
        raise ValueError("Relative depth pair set")
    supp = ["points", "visible_points", "source_time", "target_time"]
    if d.groupby(keys)[supp].nunique().ne(1).any().any():
        raise ValueError("Support varies")
    np.testing.assert_allclose(
        d.groupby(keys).first()[supp], prior[supp], atol=1e-7, rtol=0
    )
    w["relative_projective"] = prior.epe
    ref = pd.read_csv(f"results/rgb_basis_{split}/pairs.csv.gz")
    if "dataset" in ref:
        ref = ref[ref.dataset == "tum"]
    ref = (
        ref.query('method=="camflow_8_fit"')
        .rename(columns={"scene": "sequence"})
        .set_index(keys)
        .sort_index()
    )
    if not ref.index.equals(w.index):
        raise ValueError("Static-basis pair set")
    replay = (ref.epe - w.fixed8).abs()
    if replay.mean() > 0.01:
        raise ValueError("Fixed basis drift")
    seq = w.groupby(level="sequence").mean()
    draw = np.random.default_rng(2309).integers(len(seq), size=(5000, len(seq)))
    stats = []
    for method, base in [
        ("sharp", "fixed8"),
        ("pyramid", "sharp"),
        ("pyramid", "fixed8"),
        ("pyramid", "inverse_metric_projective"),
        ("pyramid", "relative_projective"),
        ("inverse_metric_projective", "relative_projective"),
        ("pyramid_oracle_upper", "sharp_oracle_upper"),
        ("sharp_oracle_upper", "fixed8_oracle_upper"),
    ]:
        v = (seq[method] - seq[base]).to_numpy()
        lo, hi = np.quantile(v[draw].mean(1), [0.025, 0.975])
        stats.append(
            dict(
                method=method,
                comparator=base,
                epe=seq[method].mean(),
                base=seq[base].mean(),
                change=v.mean(),
                lo=lo,
                hi=hi,
                wins=int((v < 0).sum()),
            )
        )
    out.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(root / "config.json", out / "config.json")
    d.to_csv(
        out / "pairs_5090.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    seq.to_csv(out / "sequences.csv")
    s = pd.DataFrame(stats)
    s.to_csv(out / "summary.csv", index=False)
    d.groupby("method")[["flow_ms", "depth_ms", "basis_ms", "fit_ms"]].median().to_csv(
        out / "timings_5090.csv"
    )
    print(s.round(5).to_string(index=False))
    print("Fixed basis replay mean/max", replay.mean(), replay.max())
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.3), layout="constrained")
    names = ["fixed8", "sharp", "pyramid"]
    for ax, suffix, title in zip(
        axes,
        ["", "_oracle_upper"],
        ["Fitted to SEA observations", "Fitted to camera labels"],
    ):
        for index, row in seq.iterrows():
            ax.plot(
                names,
                [row[n + suffix] for n in names],
                "o-",
                label=index.replace("_", " "),
                alpha=0.8,
            )
        ax.set(title=title, ylabel="Camera EPE (px)")
    axes[1].legend(fontsize=7, frameon=False)
    fig.savefig(out / "basis.png", dpi=165)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--root", type=Path, default=Path("outputs/tum-camflowplus-basis-dev")
    )
    p.add_argument(
        "--output", type=Path, default=Path("results/tum_camflowplus_basis_dev")
    )
    a = p.parse_args()
    report(a.root, a.output)
