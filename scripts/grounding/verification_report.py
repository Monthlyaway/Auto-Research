"""Export raw verifier measurements and compare frozen rejections by image group."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from operating_points import boot


def read(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def report():
    base = Path("results")
    measurements = []
    times = []
    groups = {}
    for row in read(base / "groundingme_split.csv"):
        i = int(row["id"])
        r = json.loads(
            Path(f"outputs/groundingme/verification-v1/{i}.json").read_text()
        )
        groups[i] = row["image_group"]
        if r["id"] != i or r["split"] != row["split"]:
            raise ValueError(i)
        measurements.append(r)
        if r["split"] == "test":
            times.append({k: v["ms"] for k, v in r.items() if isinstance(v, dict)})
    if len(measurements) != 1005 or len(groups) != 1005:
        raise ValueError("Incomplete verification")
    with (base / "groundingme_verification.jsonl").open("w") as f:
        for r in sorted(measurements, key=lambda r: r["id"]):
            f.write(json.dumps(r, allow_nan=False) + "\n")
    for method in (
        "global",
        "blank",
        "region",
        "mismatch",
        "coordinate",
        "both_box_questions",
    ):
        if method == "both_box_questions":
            x = [r["region"] + r["mismatch"] for r in times if "region" in r]
        else:
            x = [r[method] for r in times if method in r]
        print(method, len(x), "median/p95 ms", np.percentile(x, [50, 95]))
    decisions = read(base / "groundingme_verify_test_decisions.csv")
    correct = {}
    for r in decisions:
        correct.setdefault(r["method"], {})[int(r["id"])] = int(float(r["iou"]) >= 0.5)
    ids = sorted(correct["original"])
    primary = json.loads((base / "groundingme_thresholds.json").read_text())["primary"]
    for name in ["global", "blank", "finecops_text", "dev_text"]:
        d = np.array([correct[primary][i] - correct[name][i] for i in ids])
        print(primary, "vs", name, 100 * d.mean(), boot(d, [groups[i] for i in ids]))
    fig, ax = plt.subplots(figsize=(6.8, 4.1), layout="constrained")
    names = ["global", "blank", "bidirectional_question", "finecops_text", "dev_text"]
    labels = [
        "Global question",
        "Gray image",
        "Box questions",
        "FineCops text",
        "Development text",
    ]
    x = np.arange(len(names))
    for shift, split in [(-0.19, "dev"), (0.19, "test")]:
        rows = {
            r["method"]: r
            for r in read(base / f"groundingme_verify_{split}_scores.csv")
            if r["subset"] == "all"
        }
        ax.bar(
            x + shift,
            [float(rows[m]["delta_pp"]) for m in names],
            0.36,
            color="#507aa3" if split == "dev" else "#ad603d",
            label={"dev": "Development", "test": "Held out"}[split],
        )
    ax.axhline(0, color=".3", lw=0.8)
    ax.set_xticks(x, labels, rotation=12)
    ax.set_ylabel("Change in ACC@0.5 (percentage points)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(base / "groundingme_rejection_transfer.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    report()
