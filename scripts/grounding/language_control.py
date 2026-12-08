"""Measure how much no-target prediction can be explained by text alone."""

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

from prepare import MANIFEST, example

FINECOPS = Path("data/finecops")


def estimator():
    return make_pipeline(
        TfidfVectorizer(
            ngram_range=(1, 2), lowercase=True, sublinear_tf=True, min_df=2
        ),
        LogisticRegression(C=1.0, max_iter=500, random_state=20261208),
    )


def finecops(split):
    path = {
        "train": "expression_all_train_set",
        "val": "expression_all_val_set",
        "test": "test_expression_all",
    }[split]
    records = list(json.loads((FINECOPS / f"{path}.json").read_text()).values())
    text = [r["expression"] for r in records]
    absent = np.array(["positive_id" in r for r in records])
    kind = np.array(
        [
            r.get("negative_cate", "text" if "positive_id" in r else "positive")
            for r in records
        ]
    )
    return text, absent, kind


def run(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    external = estimator()
    train_x, train_y, _ = finecops("train")
    external.fit(train_x, train_y)
    joblib.dump(external, out / "finecops_text.joblib")
    for split in ["val", "test"]:
        x, y, kinds = finecops(split)
        scores = external.decision_function(x)
        for k in np.unique(kinds[y]):
            mask = (kinds == k) | ~y
            print(
                "FineCops",
                split,
                k,
                int(mask.sum()),
                "absence AUROC",
                roc_auc_score(y[mask], scores[mask]),
            )
    with MANIFEST.open() as f:
        rows = [
            r for r in csv.DictReader(f) if r["split"] == "dev" or args.include_test
        ]
    x = np.array([example(r)["description"] for r in rows])
    y = np.array([r["category"] == "Rejection" for r in rows])
    group = np.array([r["image_group"] for r in rows])
    dev = np.array([r["split"] == "dev" for r in rows])
    dev_ids = np.flatnonzero(dev)
    external_scores = external.decision_function(x)
    scores = np.zeros(len(rows))
    folds = np.full(len(rows), -1)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261208)
    for fold, (train, valid) in enumerate(splitter.split(x[dev], y[dev], group[dev])):
        classifier = estimator().fit(x[dev_ids[train]], y[dev_ids[train]])
        scores[dev_ids[valid]] = classifier.decision_function(x[dev_ids[valid]])
        folds[dev_ids[valid]] = fold
    if (~dev).any():
        classifier = estimator().fit(x[dev], y[dev])
        scores[~dev] = classifier.decision_function(x[~dev])
        joblib.dump(classifier, out / "groundingme_dev_text.joblib")
    path = out / ("all.csv" if args.include_test else "dev.csv")
    with path.open("w") as f:
        w = csv.writer(f)
        w.writerow(["id", "split", "group", "fold", "finecops_text", "dev_text"])
        w.writerows(
            (
                r["id"],
                r["split"],
                r["image_group"],
                folds[i],
                external_scores[i],
                scores[i],
            )
            for i, r in enumerate(rows)
        )
    for name, mask in [
        ("dev", dev),
        (
            "dev, Discriminative and Rejection",
            dev
            & np.array(
                [r["category"] in {"Discriminative", "Rejection"} for r in rows]
            ),
        ),
    ]:
        print(
            name,
            "absence AUROC",
            {
                "FineCops": roc_auc_score(y[mask], external_scores[mask]),
                "grouped dev CV": roc_auc_score(y[mask], scores[mask]),
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--include-test",
        action="store_true",
        help="Apply frozen controls to test after selecting all operating points on dev.",
    )
    p.add_argument("--output", default="outputs/groundingme/language-v1")
    run(p.parse_args())
