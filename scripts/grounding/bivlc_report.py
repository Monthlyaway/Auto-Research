"""Evaluate strict bidirectional retrieval and bootstrap by source image."""

import argparse
from pathlib import Path
import gzip
import json

import numpy as np
import pandas as pd


def run(args):
    args.output.mkdir(exist_ok=True, parents=True)
    rows = []
    for folder in args.runs:
        spec = json.loads((folder / "config.json").read_text())
        if spec["smoke"]:
            raise ValueError(folder)
        mode = spec["mode"]
        raw = []
        for i in range(2933):
            row = json.loads((folder / f"{i:04d}.json").read_text())
            if row["idx"] != i:
                raise ValueError(i)
            raw.append(row)
            for model in ["qwen"] if mode == "qwen" else ["jpeg", "rgb"]:
                s = np.asarray(row[model], dtype=float)
                if s.shape != (2, 2) or not np.isfinite(s).all():
                    raise ValueError((model, i))
                a, b = s[0, 0] > s[0, 1], s[1, 1] > s[1, 0]
                c, d = s[0, 0] > s[1, 0], s[1, 1] > s[0, 1]
                rec = dict(
                    idx=i,
                    source_hash=row["source_hash"],
                    type=row["type"],
                    model=model,
                    real_image_caption=a,
                    generated_image_caption=b,
                    original_text_image=c,
                    generated_text_image=d,
                    i2t=a and b,
                    t2i=c and d,
                    group=a and b and c and d,
                )
                if mode == "source":
                    for label, field in [
                        ("image_original_rank", model + "_source"),
                        ("text_original_rank", "text_source"),
                    ]:
                        pos, neg = row[field]
                        rec[label] = float(pos > neg) + 0.5 * float(pos == neg)
                rows.append(rec)
        (args.output / (mode + "_scores.jsonl.gz")).write_bytes(
            gzip.compress(
                "".join(
                    json.dumps(r, separators=(",", ":")) + "\n" for r in raw
                ).encode(),
                mtime=0,
            )
        )
        (args.output / (mode + "_config.json")).write_text(
            json.dumps(spec, indent=2) + "\n"
        )
    table = pd.DataFrame(rows)
    if table.groupby("idx")[["source_hash", "type"]].nunique().ne(1).any().any():
        raise ValueError("Unpaired inputs")
    stats = []
    for model, s in table.groupby("model"):
        for typ, group in [("all", s), *s.groupby("type")]:
            cols = list(
                group.drop(columns=["idx", "source_hash", "type", "model"])
                .dropna(axis=1)
                .columns
            )
            sums = group.groupby("source_hash")[cols].sum()
            counts = group.groupby("source_hash").size().reindex(sums.index).to_numpy()
            draw = np.random.default_rng(2309).integers(
                len(sums), size=(5000, len(sums))
            )
            n = counts[draw].sum(1)
            for col in cols:
                lo, hi = np.percentile(
                    sums[col].to_numpy()[draw].sum(1) / n, [2.5, 97.5]
                )
                stats.append(
                    dict(
                        type=typ,
                        model=model,
                        metric=col,
                        groups=len(group),
                        source_images=len(sums),
                        mean=group[col].mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    q = pd.DataFrame(stats)
    q.to_csv(args.output / "summary.csv", index=False)
    print(q[q.type.eq("all")].round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
