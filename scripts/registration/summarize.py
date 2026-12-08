"""Paired corner error AUC and label-assisted best-of-methods diagnostic."""
import argparse
import csv
from collections import defaultdict

import numpy as np


def auc(errors, thresholds=(1., 3., 5.)):
    errors = np.r_[0., np.sort(errors)]
    recall = np.linspace(0, 1, len(errors))
    result = []
    for t in thresholds:
        i = np.searchsorted(errors, t, side="left")
        area = np.trapezoid(np.r_[recall[:i], recall[i-1]], np.r_[errors[:i], t])
        result.append(area / t * 100)
    return np.array(result)


def read_rows(file):
    with open(file) as f:
        return list(csv.DictReader(f))


def summarize(rows, by_group=False):
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"], float(row["threshold"])].append(row)
    for (name, th), rr in sorted(groups.items()):
        for kind in ("all", "i", "v") if by_group else ("all",):
            selected = [r for r in rr if kind == "all" or r["scene"][0] == kind]
            errors = [float(r["corner_px"]) for r in selected]
            scores = auc(errors)
            print(name, th, kind, len(errors), np.round(scores, 2),
                  "avg", round(scores.mean(), 2), "median ms", round(np.median([float(r["ms"]) for r in selected]), 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file")
    p.add_argument("--groups", action="store_true")
    args = p.parse_args()
    summarize(read_rows(args.file), args.groups)
