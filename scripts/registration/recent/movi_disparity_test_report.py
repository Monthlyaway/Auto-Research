"""Test synthetic readouts and their matched input candidates on official MOVi-E."""

import argparse
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def report(a):
    def load(path):
        return pd.read_csv(path, dtype={"scene": str})

    train = pd.read_csv("results/movi_disparity_tum/checkpoints.csv")
    selected = train.loc[train.selected, "method"].item()
    test = load(a.models / "test.csv")
    keys = ["scene", "subset"]
    base = load("results/movi_depth_test/scenes.csv.gz")
    zero = load("results/movi_ablations/test_scenes.csv.gz").query(
        'method=="triangle-89"'
    )
    match = load("results/movi_camflow_matched/test_pairs.csv.gz")
    oracle = pd.concat(load(p) for p in (a.cache / "test-oracle").glob("*.csv"))
    oracle["subset"] = oracle.subset.replace({"tossed": "moving"})
    expected = base.query('method=="plane"').set_index(keys).sort_index()
    if (
        len(expected) != 999 * 3
        or not expected.xs("all", level="subset").pairs.eq(12).all()
    ):
        raise ValueError("Unexpected official subset")
    hashes = json.loads(Path("results/movi_split_audit.json").read_text())
    shared = {
        s
        for rec in hashes["shared_frames"].values()
        for split, s, _ in rec["occurrences"]
        if split == "test"
    }
    if (
        not shared.issubset(expected.index.unique("scene"))
        or hashes["shared_ordered_pairs"]
    ):
        raise ValueError("Split audit differs")
    replay = []
    for method in ["dense", "plane", "exact_train_scalar", "half_blend"]:
        raw = test.query("method==@method").set_index(keys).sort_index()
        ref = base.query("method==@method").set_index(keys).sort_index()
        delta = (raw.epe - ref.epe).abs()
        if not raw.index.equals(ref.index) or not raw.pairs.equals(ref.pairs):
            raise ValueError(method)
        replay.append(
            dict(method=method, max_abs_epe=delta.max(), mean_abs_epe=delta.mean())
        )
        np.testing.assert_allclose(
            raw.epe, ref.epe, rtol=2e-5, atol=2e-5, equal_nan=True
        )
    methods = list(train.method)
    pool = pd.concat(
        [
            test[test.method.isin(methods)],
            base[base.method.isin(["dense", "plane", "da3_sea_pnp", "spatial-89"])],
            zero,
            oracle[
                oracle.method.isin(
                    ["disparity", "disparity_triangle", "flat", "zero_triangle"]
                )
            ][[*keys, "pairs", "method", "epe"]],
        ]
    )
    for name, g in pool.groupby("method"):
        g = g.set_index(keys).sort_index()
        if (
            not g.index.equals(expected.index)
            or not g.pairs.equals(expected.pairs)
            or not g.epe.isna().eq(g.pairs == 0).all()
        ):
            raise ValueError((name, "Inconsistent support"))
    if (
        match.duplicated(["scene", "source"]).any()
        or not match.groupby("scene").size().eq(12).all()
        or len(match) != 11988
    ):
        raise ValueError("CamFlow pair set")
    cam = (
        match.groupby("scene")[["released", "matched_finetune"]]
        .mean()
        .reset_index()
        .melt(id_vars="scene", var_name="method", value_name="epe")
        .assign(subset="all", pairs=12)
    )
    if set(match.scene) != set(pool.scene):
        raise ValueError("Mismatched CamFlow scenes")
    pool = pd.concat([pool, cam], ignore_index=True)
    stats = []
    for partition, table in [
        ("official", pool),
        ("frame_disjoint", pool[~pool.scene.isin(shared)]),
    ]:
        for subset, g in table.groupby("subset"):
            p = g[g.pairs > 0].pivot(index="scene", columns="method", values="epe")
            if not np.isfinite(p).all().all() or any(
                (p.disparity_triangle - p[m]).max() > 2e-5
                for m in [*methods, "dense", "plane", "disparity"]
            ):
                raise ValueError((subset, "Containment and finite support"))
            draw = np.random.default_rng(2309).integers(len(p), size=(5000, len(p)))
            for name in methods:
                for comp in p.columns.difference(methods):
                    delta = (p[name] - p[comp]).to_numpy()
                    lo, hi = np.quantile(delta[draw].mean(1), [0.025, 0.975])
                    stats.append(
                        dict(
                            partition=partition,
                            subset=subset,
                            method=name,
                            selected=name == selected,
                            comparator=comp,
                            scenes=len(p),
                            epe=p[name].mean(),
                            base=p[comp].mean(),
                            change=delta.mean(),
                            lo=lo,
                            hi=hi,
                            wins=(delta < 0).sum(),
                        )
                    )
    out = a.output
    out.mkdir(exist_ok=True, parents=True)
    pool.to_csv(
        out / "scenes.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    stats = pd.DataFrame(stats)
    stats.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(replay).to_csv(out / "replay.csv", index=False)
    shutil.copyfile(a.cache / "config.json", out / "cache_config.json")
    pairs = oracle.drop_duplicates("scene")
    pairs[["scene", "candidate_fallbacks", "median_candidate_ms"]].to_csv(
        out / "candidates_4090d.csv", index=False
    )
    view = stats.query(
        'selected and partition=="official" and comparator=="triangle-89"'
    )
    print(view.round(5).to_string(index=False))
    print(
        stats.query('selected and partition=="official" and subset=="all"')
        .round(5)
        .to_string(index=False)
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7), layout="constrained")
    pivot = pool.query('subset=="all"').pivot(
        index="scene", columns="method", values="epe"
    )
    x = pivot["triangle-89"].to_numpy()
    y = pivot[selected].to_numpy()
    lower = min(x.min(), y.min())
    upper = max(x.max(), y.max())
    axes[0].loglog(x, y, ".", ms=3, alpha=0.5)
    axes[0].plot([lower, upper], [lower, upper], color=".5", lw=0.8)
    axes[0].set(xlabel="Zero-triangle EPE (px)", ylabel="Disparity-triangle EPE (px)")
    v = view.set_index("subset").loc[["all", "background", "moving"]]
    axes[1].errorbar(
        v.change,
        range(3),
        xerr=np.stack([v.change - v.lo, v.hi - v.change]),
        fmt="o",
        capsize=3,
    )
    axes[1].axvline(0, color=".5", lw=0.8)
    axes[1].set(
        yticks=list(range(3)),
        yticklabels=["All", "Background", "Tossed objects"],
        xlabel="Disparity minus zero-triangle EPE (px)",
    )
    fig.savefig(out / "disparity.png", dpi=165)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=Path("outputs/movi-disparity-models"))
    p.add_argument("--cache", type=Path, default=Path("outputs/movi-disparity-edge"))
    p.add_argument("--output", type=Path, required=True)
    report(p.parse_args())
