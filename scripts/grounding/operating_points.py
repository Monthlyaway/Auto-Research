"""Fit rejection thresholds on development ACC and evaluate frozen decisions."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np


def scores(v, text):
    # Every score increases with evidence for absence.
    result = {k: -v[k]["yes_minus_no"] for k in ("global", "blank")}
    result["visual_minus_blank"] = result["global"] - result["blank"]
    if "region" in v:
        result["region"] = -v["region"]["yes_minus_no"]
        result["mismatch"] = v["mismatch"]["yes_minus_no"]
        result["bidirectional_question"] = (result["region"] + result["mismatch"]) / 2
    else:
        result.update(region=-np.inf, mismatch=-np.inf, bidirectional_question=-np.inf)
    result["coordinate"] = (
        -v["coordinate"]["mean_probability"] if v["coordinate"] else -np.inf
    )
    result.update({k: float(text[k]) for k in ("finecops_text", "dev_text")})
    return result


def gather(args):
    reference = [
        json.loads(line) for line in Path(args.reference).read_text().splitlines()
    ]
    with open(args.text) as f:
        text = {int(r["id"]): r for r in csv.DictReader(f)}
    rows = []
    for r in reference:
        if r["split"] != args.split:
            continue
        v = json.loads((Path(args.directory) / f"{r['id']}.json").read_text())
        t = text[r["id"]]
        if (v["id"], v["split"], t["group"], t["split"]) != (
            r["id"],
            args.split,
            r["image_group"],
            args.split,
        ):
            raise ValueError(r["id"])
        rows.append((r, scores(v, t), v))
    assert len(rows) == (244 if args.split == "dev" else 761)
    return rows


def select(score, original, absent):
    # Higher cutoffs win ties (fewest changed predictions).
    candidates = [None, *np.unique(score[np.isfinite(score)])[::-1].tolist()]

    def correct(t):
        if t is None:
            return original.sum()
        return np.where(score >= t, absent, original).sum()

    return max(candidates, key=correct)


def boot(delta, groups):
    _, inv = np.unique(groups, return_inverse=True)
    counts = np.bincount(inv)
    sums = np.bincount(inv, weights=delta)
    rng = np.random.default_rng(20261209)
    take = rng.integers(len(counts), size=(2500, len(counts)))
    return np.percentile(100 * sums[take].sum(1) / counts[take].sum(1), [2.5, 97.5])


def report(args):
    rows = gather(args)
    absent = np.array([r["category"] == "Rejection" for r, _, _ in rows])
    ref = np.array([r["official_iou"] for r, _, _ in rows])
    groups = np.array([r["image_group"] for r, _, _ in rows])
    cats = np.array([r["category"] for r, _, _ in rows])
    names = list(rows[0][1])
    original = ref >= 0.5
    eligible = np.array([r["raw_bbox"] != [0] * 4 for r, _, _ in rows])
    signals = {
        k: np.array([s[k] if ok else -np.inf for (_, s, _), ok in zip(rows, eligible)])
        for k in names
    }
    config = Path(args.thresholds)
    if args.split == "dev":
        thresholds = {k: select(x, original, absent) for k, x in signals.items()}
        methods = [
            "global",
            "region",
            "mismatch",
            "bidirectional_question",
            "visual_minus_blank",
            "coordinate",
        ]

        def acc(k):
            t = thresholds[k]
            return (
                np.where(signals[k] >= t, absent, original).sum()
                if t is not None
                else original.sum()
            )

        # Prespecified ordering resolves equal ACC for the primary visual method.
        spec = dict(
            primary=max(methods, key=acc),
            thresholds=thresholds,
            development_n=len(rows),
            objective="ACC@0.5; preserve existing nulls; choose the highest cutoff among tied maximizers",
        )
        if config.exists() and json.loads(config.read_text()) != spec:
            raise ValueError("Development configuration differs")
        config.write_text(json.dumps(spec, indent=2, allow_nan=False) + "\n")
    spec = json.loads(config.read_text())
    out = []
    decisions = []
    for k in ["original", *names]:
        cut = spec["thresholds"].get(k)
        reject = np.zeros(len(rows), bool) if cut is None else signals[k] >= cut
        iou = np.where(reject, absent.astype(int), ref)
        for subset, mask in [
            ("all", np.ones(len(rows), bool)),
            (
                "discriminative_rejection",
                np.isin(cats, ["Discriminative", "Rejection"]),
            ),
        ]:
            ok = iou[mask] >= 0.5
            delta = ok.astype(int) - original[mask]
            lo, hi = boot(delta, groups[mask])
            out.append(
                dict(
                    split=args.split,
                    subset=subset,
                    method=k,
                    n=mask.sum(),
                    acc50=100 * ok.mean(),
                    acc75=100 * (iou[mask] >= 0.75).mean(),
                    acc90=100 * (iou[mask] >= 0.9).mean(),
                    delta_pp=100 * delta.mean(),
                    lo=lo,
                    hi=hi,
                    absent_recovered=(reject & absent & mask).sum(),
                    positive_correct_lost=(reject & original & ~absent & mask).sum(),
                    extra_rejections=(reject & mask).sum(),
                )
            )
        for idx, (r, s, _) in enumerate(rows):
            val = s.get(k)
            decisions.append(
                dict(
                    id=r["id"],
                    split=args.split,
                    method=k,
                    score=val if val is not None and np.isfinite(val) else "",
                    reject=int(reject[idx]),
                    iou=iou[idx],
                )
            )
    for name, data in [("scores", out), ("decisions", decisions)]:
        with open(f"{args.output}_{name}.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=data[0])
            w.writeheader()
            w.writerows(data)
    for r in out:
        if r["subset"] == "all":
            print(
                r["method"],
                round(r["acc50"], 2),
                r["absent_recovered"],
                r["positive_correct_lost"],
            )
    print("Primary", spec["primary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reference", default="results/groundingme_reference.jsonl")
    p.add_argument("--directory", default="outputs/groundingme/verification-v1")
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--thresholds", default="results/groundingme_thresholds.json")
    p.add_argument("--text", required=True)
    p.add_argument("--output", required=True)
    report(p.parse_args())
