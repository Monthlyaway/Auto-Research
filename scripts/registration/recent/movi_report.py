"""Report MOVi-E scene-paired camera error and the source of recoverable gains."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def oracle(folder, extra=()):
    parts = []
    for path in (folder, *extra):
        files = sorted(path.glob("*-of-00064.csv"))
        if len(files) != 64:
            raise ValueError(("Incomplete validation shards", path))
        parts.extend(pd.read_csv(f, dtype={"scene": str}) for f in files)
    d = pd.concat(parts, ignore_index=True)
    if d.duplicated(["scene", "frame", "method"]).any():
        raise ValueError("Repeated prediction")
    methods = set(d.method)
    required = {
        "zero",
        "sea_native",
        "sea_native_plane",
        "rendered_flow",
        "moving_mask_oracle",
        "instance_oracle",
        "point_oracle",
    }
    if (
        not required <= methods
        or d.scene.nunique() != 250
        or len(d) != 250 * 12 * len(methods)
    ):
        raise ValueError("Incomplete MOVi-E evaluation")
    rows = []
    for (scene, method), g in d.groupby(["scene", "method"]):
        if (
            sorted(g.frame) != list(range(0, 24, 2))
            or not (g.frame + 1 == g.target).all()
        ):
            raise ValueError(scene)
        for subset in ("all", "moving", "static", "background"):
            x = g[subset + "_epe"]
            rows.append(
                dict(
                    scene=scene,
                    method=method,
                    subset=subset,
                    pairs=x.count(),
                    epe=x.mean(),
                )
            )
    return pd.DataFrame(rows)


def report(data, out, figure):
    rows = []
    for subset, g in data.groupby("subset"):
        scores = g.pivot(index="scene", columns="method", values="epe")
        valid = scores.notna().all(axis=1)
        if (scores.notna().any(axis=1) != valid).any():
            raise ValueError("Unequal subset coverage")
        s = scores[valid]
        rng = np.random.default_rng(20261209)
        draw = rng.integers(len(s), size=(5000, len(s)))
        base = "sea_native" if "sea_native" in s else "dense"
        plane = "sea_native_plane" if "sea_native_plane" in s else "plane"
        for method in s:
            for cmp in (base, plane):
                delta = (s[method] - s[cmp]).to_numpy()
                lo, hi = np.percentile(delta[draw].mean(1), [2.5, 97.5])
                rows.append(
                    dict(
                        subset=subset,
                        scenes=len(s),
                        method=method,
                        comparator=cmp,
                        mean=s[method].mean(),
                        change=delta.mean(),
                        lo=lo,
                        hi=hi,
                        median_scene=s[method].median(),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(out, index=False)
    print(
        table[table.subset.eq("all") & table.comparator.eq(base)]
        .round(4)
        .to_string(index=False)
    )
    if figure:
        fig, axes = plt.subplots(1, 2, figsize=(10, 5.1), layout="constrained")
        for subset, ax in zip(["all", "moving"], axes):
            metric = table[
                table.comparator.eq(base) & table.subset.eq(subset)
            ].sort_values("mean")
            ax.barh(metric.method, metric["mean"], color="#157b87")
            ax.set(xlabel="Camera displacement EPE (px)", title=subset)
            if metric["mean"].max() > 100:
                ax.set_xscale("symlog", linthresh=0.1)
                ax.set_xlabel("Camera displacement EPE (px, log above 0.1)")
        fig.savefig(figure, dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--oracle-folder", type=Path)
    p.add_argument("--extra-validation-folders", type=Path, nargs="*", default=[])
    p.add_argument("--scene-table", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--plot", type=Path)
    a = p.parse_args()
    if a.oracle_folder:
        data = oracle(a.oracle_folder, a.extra_validation_folders)
        data.to_csv(a.scene_table, index=False)
    else:
        data = pd.read_csv(a.scene_table, dtype={"scene": str})
        if data.scene.nunique() != 999:
            raise ValueError("Incomplete independent test")
    report(data, a.output, a.plot)
