"""Verify complete predictions and report official and fixed-convention accuracy."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load(manifest, directory, split):
    rows = []
    with manifest.open() as f:
        for r in csv.DictReader(f):
            if split and r["split"] != split:
                continue
            record = json.loads((directory / f"{r['id']}.json").read_text())
            if (record["id"], record["split"], record["category"]) != (
                int(r["id"]),
                r["split"],
                r["category"],
            ):
                raise ValueError("Prediction and manifest disagree")
            rows.append(dict(**record, image_group=r["image_group"]))
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated sample")
    return rows


def summarize(rows):
    for cat in ["All", "Discriminative", "Spatial", "Limited", "Rejection"]:
        records = [r for r in rows if r["category"] == cat or cat == "All"]
        official = np.array([r["official_iou"] for r in records])
        normalized = np.array([r["normalized_iou"] for r in records])
        zeros = [r for r in records if r["raw_bbox"] == [0] * 4]
        rejection = sum(
            r["category"] == "Rejection" and r["official_iou"] < 0.5 for r in records
        )
        valid = [r for r in records if r["category"] != "Rejection"]
        yield dict(
            category=cat,
            n=len(records),
            acc_50=100 * np.mean(official >= 0.5),
            acc_75=100 * np.mean(official >= 0.75),
            acc_90=100 * np.mean(official >= 0.9),
            normalized_acc_50=100 * np.mean(normalized >= 0.5),
            oracle_absence_gain_pp=rejection * 100 / len(records),
            positive_acc_50=100
            * sum(r["official_iou"] >= 0.5 for r in valid)
            / len(valid)
            if valid
            else None,
            explicit_null=sum(r["explicit_null"] for r in records),
            zero_without_explicit_null=sum(not r["explicit_null"] for r in zeros),
            eos=sum(r["eos"] for r in records),
            median_ms=np.median([r["inference_ms"] for r in records]),
            p95_ms=np.quantile([r["inference_ms"] for r in records], 0.95),
            max_mib=max(r["peak_allocated_mib"] for r in records),
        )


def main(args):
    rows = load(Path(args.manifest), Path(args.directory), args.split)
    groups = ["all", "dev", "test"] if not args.split else [args.split]
    summaries = []
    for split in groups:
        subset = [r for r in rows if split == "all" or split == r["split"]]
        summaries.extend(dict(split=split, **s) for s in summarize(subset))
    with Path(args.output).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)
    if args.predictions:
        with Path(args.predictions).open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    for r in summaries:
        print(
            r["split"],
            r["category"],
            r["n"],
            *[round(r[k], 2) for k in ("acc_50", "acc_75", "acc_90", "median_ms")],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--directory", default="outputs/groundingme/qwen3-vl-8b-reference-v1"
    )
    p.add_argument("--manifest", default="results/groundingme_split.csv")
    p.add_argument("--split", choices=["dev", "test"])
    p.add_argument("--output", required=True)
    p.add_argument("--predictions")
    main(p.parse_args())
