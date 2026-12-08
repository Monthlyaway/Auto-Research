"""Compare dense and projected flow on identical clean/challenging displacement labels."""

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def make_bindings(path):
    from ghof_final import sources

    c, f, links = sources()
    with path.open("w") as out:
        writer = csv.DictWriter(
            out,
            fieldnames=[
                "final_id",
                "category",
                "name",
                "clean_id",
                "same_src",
                "same_dst",
                "same_sensor",
                "src_rgb_mae",
                "dst_rgb_mae",
            ],
        )
        writer.writeheader()
        for i, r in enumerate(f):
            k = links.get(i)
            extra = {}
            if k is not None:
                a = c[k]
                for col, key in [("src", "img1"), ("dst", "img2")]:
                    extra["same_" + col] = int(np.array_equal(a[key], r[key]))
                    extra[col + "_rgb_mae"] = np.mean(
                        np.abs(a[key].astype(float) - r[key])
                    )
                extra["same_sensor"] = int(np.array_equal(a["homo"], r["homo"]))
            writer.writerow(
                dict(
                    final_id=i, category=r["split"], name=r["idx"], clean_id=k, **extra
                )
            )


def paired_summary(df, col_a, col_b):
    rng = np.random.default_rng(20261209)
    means, draws = [], []
    for _, block in df.groupby("category", sort=True):
        a = block[[col_a, col_b]].to_numpy()
        if not np.isfinite(a).all():
            raise ValueError((col_a, col_b))
        _, ids = np.unique(block.component, return_inverse=True)
        n = np.bincount(ids)
        s = np.bincount(ids, weights=a[:, 1] - a[:, 0])
        pick = rng.integers(len(n), size=(5000, len(n)))
        draws.append(s[pick].sum(1) / n[pick].sum(1))
        means.append(a.mean(0))
    av, bv = np.mean(means, axis=0)
    lo, hi = np.percentile(np.mean(draws, axis=0), [2.5, 97.5])
    return dict(
        pairs=len(df),
        groups=df.component.nunique(),
        base=av,
        value=bv,
        change=bv - av,
        lo=lo,
        hi=hi,
    )


def report(args):
    table = pd.concat([pd.read_csv(p) for p in args.files], ignore_index=True)
    links = pd.read_csv(args.bindings).dropna(subset=["clean_id"]).set_index("final_id")
    meta = pd.read_csv("results/ghof_scene_overlap.csv").set_index("sample")
    if len(links) != 241 or links.clean_id.nunique() != 241:
        raise ValueError("Unexpected clean/final mapping")
    rows = []
    for method, group in table.groupby("method"):
        clean = group[group.split == "clean"].set_index("sample")
        final = group[group.split == "final"].set_index("sample")
        if (
            not clean.index.is_unique
            or not final.index.is_unique
            or set(clean.index) != set(range(254))
            or set(final.index) != set(range(276))
        ):
            raise ValueError(("Incomplete model", method))
        for split, data in [("clean", clean), ("final", final), ("combined", group)]:
            for metric in ("epe", "pck1", "pck5"):
                rows.append(
                    dict(
                        comparison=split,
                        method=method,
                        metric=metric,
                        pairs=len(data),
                        value=data.groupby("category")[metric].mean().mean(),
                        median_ms=data.ms.median(),
                    )
                )
        for metric in (
            "epe",
            "pck1",
            "pck5",
            "static_mask_epe",
            "valid_static_epe",
            "outside_mask_epe",
        ):
            paired = links.copy()
            ids = paired.clean_id.astype(int)
            paired["component"] = meta.loc[ids].component.to_numpy()
            paired["a"] = clean.loc[ids, metric].to_numpy()
            paired["b"] = final.loc[paired.index, metric].to_numpy()
            if not np.array_equal(
                final.loc[paired.index, "clean_id"], ids
            ) or not np.array_equal(clean.loc[ids, "category"], paired.category):
                raise ValueError("Pair mismatch")
            rows.append(
                dict(
                    comparison="paired_final_minus_clean",
                    method=method,
                    metric=metric,
                    **paired_summary(paired, "a", "b"),
                )
            )
            if metric == "epe":
                for category, part in paired.groupby("category"):
                    rows.append(
                        dict(
                            comparison="paired_" + category,
                            method=method,
                            metric=metric,
                            **paired_summary(part, "a", "b"),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(args.output, index=False)
    print(
        df[
            df.metric.eq("epe")
            & df.comparison.isin(["clean", "final", "paired_final_minus_clean"])
        ][["comparison", "method", "pairs", "value", "change", "lo", "hi"]].to_string(
            index=False
        )
    )
    if args.plot:
        sub = df[
            df.comparison.str.startswith("paired_")
            & ~df.comparison.eq("paired_final_minus_clean")
            & df.method.isin(["dense", "plane", "gyroflowplus"])
        ]
        fig, ax = plt.subplots(figsize=(6.8, 3.7), layout="constrained")
        for m, g in sub.groupby("method"):
            ax.plot(g.comparison.str.removeprefix("paired_"), g.change, "o-", label=m)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set(
            ylabel="Challenging − clean full-image EPE (px)",
            xlabel="Published condition",
        )
        ax.legend(frameon=False)
        fig.savefig(args.plot, dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--bindings", type=Path, default=Path("results/ghof_final_bindings.csv")
    )
    p.add_argument("--audit", action="store_true")
    p.add_argument("--files", nargs="+", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--plot", type=Path)
    a = p.parse_args()
    if a.audit:
        make_bindings(a.bindings)
    if a.files:
        report(a)
