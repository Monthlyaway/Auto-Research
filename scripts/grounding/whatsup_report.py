"""Score two released What'sUp object-set protocols with paired cluster intervals."""

import argparse
import json
import gzip
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def axis(s):
    return "horizontal" if "left of" in s or "right of" in s else "other"


def report(root, output):
    config = json.loads((root / "config.json").read_text())
    if config["smoke"]:
        raise ValueError("Smoke run")
    pred = []
    raw = []
    for split, n in [("A", 412), ("B", 408)]:
        for i in range(n):
            d = json.loads((root / f"{split}-{i:04d}.json").read_text())
            if (d["idx"], d["split"]) != (i, split):
                raise ValueError(i)
            raw.append(d)
            options = d["captions"]
            gold = int(d["target"])
            for mode in ("multiple", "independent"):
                original, flipped = [
                    np.asarray(d[k][mode], float) for k in ("original", "reflected")
                ]
                times = [float(d[k][mode + "_ms"]) for k in ("original", "reflected")]
                if not np.isfinite([original, flipped]).all():
                    raise ValueError(i)
                for view, score, ms in [
                    ("original", original, times[0]),
                    ("reflected", flipped, times[1]),
                    ("combined", (original + flipped) * 0.5, sum(times)),
                ]:
                    pred.append(
                        dict(
                            split=split,
                            idx=i,
                            group=" | ".join(sorted(options)),
                            axis=axis(options[gold]),
                            mode=mode,
                            view=view,
                            correct=int(score.argmax() == gold),
                            ms=ms,
                        )
                    )
    d = pd.DataFrame(pred)
    output.mkdir(exist_ok=True, parents=True)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    payload = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in raw)
    (output / "scores.jsonl.gz").write_bytes(gzip.compress(payload.encode(), mtime=0))
    d.groupby(["split", "mode", "view", "axis"]).correct.agg(
        images="size", correct="sum", accuracy="mean"
    ).to_csv(output / "by_axis.csv")
    d.to_csv(
        output / "predictions.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    result = []
    for (split, mode), g in d.groupby(["split", "mode"]):
        piv = g.pivot(
            index=["group", "axis", "idx"], columns="view", values="correct"
        ).reset_index()
        if not piv.groupby(["group", "axis"]).size().eq(2).all():
            raise ValueError("Incomplete pair")
        overall = piv.groupby("group")[["original", "reflected", "combined"]].mean()
        pair = piv.groupby(["group", "axis"])[
            ["original", "reflected", "combined"]
        ].min()
        for metric, scores in [
            ("image", overall),
            ("pair", pair.groupby(level="group").mean()),
            ("set", pair.groupby(level="group").min()),
        ]:
            rng = np.random.default_rng(20261209)
            pick = rng.integers(len(scores), size=(5000, len(scores)))
            for view in scores:
                change = (scores[view] - scores.original).to_numpy()
                lo, hi = np.percentile(change[pick].mean(axis=1), [2.5, 97.5])
                result.append(
                    dict(
                        split=split,
                        mode=mode,
                        metric=metric,
                        view=view,
                        groups=len(scores),
                        accuracy=scores[view].mean(),
                        change=change.mean(),
                        lo=lo,
                        hi=hi,
                        median_ms=g.loc[g.view == view, "ms"].median(),
                    )
                )
    t = pd.DataFrame(result)
    t.to_csv(output / "summary.csv", index=False)
    print(
        t.query('metric=="image" and view!="reflected"').round(4).to_string(index=False)
    )
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.5), layout="constrained", sharey=True)
    for split, ax in zip("AB", axs):
        for mode, shift in [("multiple", -0.09), ("independent", 0.09)]:
            rows = (
                t[(t.split == split) & (t["mode"] == mode) & (t.view == "combined")]
                .set_index("metric")
                .loc[["image", "pair", "set"]]
            )
            ax.errorbar(
                np.arange(3) + shift,
                rows.change * 100,
                yerr=np.stack([rows.change - rows.lo, rows.hi - rows.change]) * 100,
                fmt="o",
                capsize=3,
                label=mode,
            )
        ax.axhline(0, c="0.5", lw=0.8)
        ax.set(
            title=f"Controlled {split}",
            xticks=np.arange(3),
            xticklabels=["Image", "Pair", "Set"],
        )
    axs[0].set_ylabel("Change with reflection (percentage points)")
    axs[1].legend(frameon=False)
    fig.savefig(output / "reflection.png", dpi=180)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report(args.root, args.output)
