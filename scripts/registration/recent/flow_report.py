"""Compare dense flow with its homography and camera-specific baselines."""

import argparse
import csv
import numpy as np
import matplotlib.pyplot as plt


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def compare(files, audit, output, figure):
    meta = sorted(read(audit), key=lambda r: int(r["sample"]))
    if [int(r["sample"]) for r in meta] != list(range(254)):
        raise ValueError(audit)
    categories = np.array([r["category"] for r in meta])
    clusters = np.array([int(r["component"]) for r in meta])
    labels = sorted(set(categories))
    predictions = {}
    for file in files:
        for r in read(file):
            m = r["method"]
            i = int(r["sample"])
            if i in predictions.setdefault(m, {}) or r["category"] != categories[i]:
                raise ValueError((file, i, m))
            predictions[m][i] = r
    values = {}
    for m, items in predictions.items():
        if set(items) != set(range(254)):
            raise ValueError(m)
        values[m] = np.array(
            [
                [float(items[i][c]) for c in ["epe", "pme", "valid_epe", "ms"]]
                for i in range(254)
            ]
        )
    result = []
    for m, x in values.items():
        pri = m.removesuffix("_plane") if m.endswith("_plane") else "released"
        idx = [np.flatnonzero(categories == c) for c in labels]
        macro = np.mean([x[i].mean(0) for i in idx], 0)
        v = values[pri]
        rng = np.random.default_rng(20261209)
        samples = []
        for ix in idx:
            _, group = np.unique(clusters[ix], return_inverse=True)
            n = np.bincount(group)
            draw = rng.integers(len(n), size=(5000, len(n)))
            changes = x[ix, :3] - v[ix, :3]
            sums = np.stack([np.bincount(group, weights=z) for z in changes.T], axis=1)
            samples.append(sums[draw].sum(1) / n[draw].sum(1)[:, None])
        ci = np.percentile(np.mean(samples, 0), [2.5, 97.5], axis=0)
        for j, k in enumerate(["epe", "pme", "valid_epe"]):
            delta = macro[j] - np.mean([v[i, j].mean() for i in idx])
            result.append(
                dict(
                    method=m,
                    metric=k,
                    macro=macro[j],
                    comparator=pri,
                    change=delta,
                    ci_low=ci[0, j],
                    ci_high=ci[1, j],
                    median_ms=np.median(x[:, 3]),
                    **{c: x[i, j].mean() for c, i in zip(labels, idx)},
                )
            )
            print(m, k, *np.round([macro[j], delta, *ci[:, j], np.median(x[:, 3])], 4))
    with open(output, "w") as f:
        w = csv.DictWriter(f, fieldnames=result[0])
        w.writeheader()
        w.writerows(result)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for j, ax in enumerate(axes):
        for m, color in [
            ("raft", "#7158a1"),
            ("sea_native", "#087e8b"),
            ("waft", "#b86b30"),
        ]:
            a = np.array([values[m][categories == c, j].mean() for c in labels])
            b = np.array(
                [values[m + "_plane"][categories == c, j].mean() for c in labels]
            )
            ax.plot(
                labels,
                b - a,
                "o-",
                label={"raft": "RAFT", "sea_native": "SEA-RAFT M", "waft": "WAFT A1"}[
                    m
                ],
                c=color,
            )
        ax.axhline(0, color="0.4", lw=0.8)
        ax.set(
            ylabel="Projected − dense error (px)",
            title=["Static-mask flow EPE", "Upper-half homography PME"][j],
        )
        ax.grid(axis="y", alpha=0.23)
    axes[0].legend(frameon=False)
    fig.savefig(figure, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--motion", default="results/ghof_camflow_5090.csv")
    p.add_argument("--generic", default="results/ghof_generic_4090d.csv")
    p.add_argument("--meta", default="results/ghof_label_geometry.csv")
    p.add_argument("--output", default="results/ghof_generic_summary.csv")
    p.add_argument("--figure", default="results/ghof_generic_projection.png")
    a = p.parse_args()
    compare([a.motion, a.generic], a.meta, a.output, a.figure)
