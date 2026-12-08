"""Score controlled horizontal flips and matched JPEG settings on the same images."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def run(args):
    old = pd.read_csv("results/finecops_flip_pixels.csv", dtype={"source_image": str})
    cut = json.loads(Path("results/groundingme_thresholds.json").read_text())[
        "thresholds"
    ]["global"]
    spec = json.loads((args.root / "config.json").read_text())
    if spec["smoke"] or len(old) != 1555 or old.edit_id.duplicated().any():
        raise ValueError("Incomplete experiment")
    obs = []
    labels = ("original", "released", "mirror", "compressed", "compressed_mirror")
    for idx in old.edit_id:
        r = json.loads((args.root / (str(idx) + ".json")).read_text())
        if r["edit_id"] != idx:
            raise ValueError(idx)
        obs.append(
            dict(
                edit_id=idx,
                source_image=str(r["source_image"]),
                codec_mirror_mae=r["codec_mirror_mae"],
                **{k: r[k]["yes_minus_no"] for k in labels},
                **{k + "_ms": r[k]["ms"] for k in labels},
            )
        )
    d = old[
        ["edit_id", "source_image", "direct_word", "original_yes", "edited_yes"]
    ].merge(pd.DataFrame(obs), on=["edit_id", "source_image"], validate="one_to_one")
    if (
        len(d) != 1555
        or not d.original.eq(d.original_yes).all()
        or not d.released.eq(d.edited_yes).all()
    ):
        raise ValueError("Mismatch with stored verifier")
    args.output.mkdir(parents=True, exist_ok=True)
    d.to_csv(
        args.output / "pairs.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    (args.output / "config.json").write_text(json.dumps(spec, indent=2) + "\n")
    stats = []
    for typ, g in [
        ("all", d),
        ("explicit", d[d.direct_word]),
        ("no_explicit", d[~d.direct_word]),
    ]:
        dep = g.source_image
        rng = np.random.default_rng(2309)
        draw = rng.integers(dep.nunique(), size=(5000, dep.nunique()))

        def rank(a, b):
            return (a > b).astype(float) + 0.5 * (a == b)

        def paired(a, b):
            return (-a < cut) & (-b >= cut)

        for label, a, b in [
            ("released", "original", "released"),
            ("pristine", "original", "mirror"),
            ("matched_codec", "compressed", "compressed_mirror"),
            ("recode_original", "original", "compressed"),
            ("recode_mirror", "mirror", "compressed_mirror"),
        ]:
            v = pd.DataFrame(
                dict(
                    rank=rank(g[a], g[b]),
                    both=paired(g[a], g[b]),
                    margin=g[a] - g[b],
                    rank_change=rank(g[a], g[b]) - rank(g.original, g.released),
                    source_image=dep,
                )
            ).groupby("source_image")
            n = v.size().to_numpy()
            sums = v.sum()
            for col in ["rank", "both", "margin", "rank_change"]:
                vals = sums[col].to_numpy()
                lo, hi = np.percentile(vals[draw].sum(1) / n[draw].sum(1), [2.5, 97.5])
                stats.append(
                    dict(
                        subset=typ,
                        comparison=label,
                        metric=col,
                        pairs=len(g),
                        sources=len(n),
                        mean=vals.sum() / len(g),
                        lo=lo,
                        hi=hi,
                    )
                )
    t = pd.DataFrame(stats)
    t.to_csv(args.output / "summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.8, 3.3), layout="constrained")
    order = ["released", "pristine", "matched_codec"]
    for j, typ in enumerate(["all", "explicit", "no_explicit"]):
        s = (
            t[(t.subset == typ) & (t.metric == "rank")]
            .set_index("comparison")
            .loc[order]
        )
        ax.errorbar(
            np.arange(3) + (j - 1) * 0.14,
            s["mean"] * 100,
            yerr=np.stack([s["mean"] - s.lo, s.hi - s["mean"]]) * 100,
            fmt="o",
            label=typ,
            capsize=2,
        )
    ax.set(
        ylabel="Original ranked higher (%)",
        xticks=np.arange(3),
        xticklabels=["Released edit", "Exact reflection", "Same JPEG codec"],
    )
    ax.legend(frameon=False)
    fig.savefig(args.output / "reflection_codec.png", dpi=170)
    print(t.query('subset=="all" and metric=="rank"').round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    run(p.parse_args())
