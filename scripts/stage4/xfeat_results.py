"""Archive native pose outcomes, downstream validation and observed optimization curves."""
import argparse
import json
from pathlib import Path
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from openloris_office import freeze
from rsvi_pose_report import auc
from slim_plan import PLAN, STORE

OUT = Path("results/stage4_xfeat_local")
TRAIN = STORE/"refiner-xfeat-star-local-seed66"
MONITOR = STORE/"validation-first-snapshots-edge04"


def native():
    run = Path("outputs/stage4-xfeat-native-mega")
    scores = json.loads((run/"scores.json").read_text())
    manifest = pd.read_csv("results/stage3_megadepth/manifest.csv")
    rows = [json.loads((run/f"{i:04d}.json").read_text()) for i in range(1500)]
    assert [r["i"] for r in rows] == list(range(1500))
    keys = [tuple(r["names"]) for r in rows]
    # The release contains a different presentation order from the RoMa lists.
    assert Counter(keys) == Counter(map(tuple, manifest[["image1","image2"]].values))
    table = pd.DataFrame([dict(i=r["i"], first=r["names"][0], second=r["names"][1], points=r["points"],
                               error=r["error"]) for r in rows])
    table.to_csv(OUT/"native-mega-pairs.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    assert scores["pairs"] == len(table) and scores["failures"] == int(table.error.isna().sum())
    err = table.error.fillna(90).to_numpy()
    freeze(OUT/"native-mega-config.json", json.loads((run/"config.json").read_text()))
    summary = dict(pairs=len(table), failures=scores["failures"], median_points=float(table.points.median()))
    for k in (5, 10, 20):
        v = float(100*auc(err, k))
        np.testing.assert_allclose(v, scores["auc"][f"auc@{k}"], atol=1.e-10)
        summary[f"auc{k}"] = v
    pd.DataFrame([summary]).to_csv(OUT/"native-mega.csv", index=False)
    print(summary)


def native_scan():
    run = Path("outputs/stage4-xfeat-native-scannet")
    config = json.loads((run/"config.json").read_text())
    summary = pd.DataFrame(json.loads((run/"scores.json").read_text()))
    with np.load("data/scannet1500/test.npz") as data:
        keys = data["name"]
    rows = []
    for i, key in enumerate(keys):
        rec = json.loads((run/f"{i:04d}.json").read_text())
        assert rec["i"] == i and rec["key"] == key.tolist()
        for th, e in zip(config["cutoffs"], rec["errors"], strict=True):
            rows.append(dict(i=i, scene=int(key[0]), sub=int(key[1]), frame_a=int(key[2]), frame_b=int(key[3]),
                             cutoff=th, points=rec["points"], error=e))
    df = pd.DataFrame(rows)
    assert len(df) == 1500*12 and len(summary) == 12 and summary.primary.sum() == 1
    for row in summary.itertuples():
        subset = df[df.cutoff == row.cutoff]
        assert len(subset) == row.pairs and int(subset.error.isna().sum()) == row.failures
        for k in (5, 10, 20):
            np.testing.assert_allclose(100*auc(subset.error.fillna(90.), k), getattr(row, f"auc{k}"))
    df.to_csv(OUT/"native-scan-trials.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    summary.to_csv(OUT/"native-scan.csv", index=False)
    freeze(OUT/"native-scan-config.json", config)
    print(summary[summary.primary].to_string(index=False))


def curves():
    observed = sorted(TRAIN.glob("intervals/*.json"))
    rows, last = [], {}
    for f in observed:
        rec = json.loads(f.read_text())
        epoch = rec["epoch"]
        current = np.array(rec["epoch_totals"])
        delta = current-last.get(epoch, np.zeros_like(current))
        if delta[-1] > 0:
            rows.append(dict(epoch=epoch, steps=rec["steps"], draws=rec["draws"], supervised=rec["supervised_pairs"],
                             labeled_points=int(delta[2]), recoverable=int(delta[3]), lr=rec["lr"],
                             localization=delta[0]/delta[-1], acceptance=delta[1]/delta[-1]))
        last[epoch] = current
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"training-curve.csv", index=False)
    val_file = TRAIN/"curves.json"
    validation = json.loads(val_file.read_text()) if val_file.is_file() else []
    fig, axes = plt.subplots(2 + int(bool(validation)), 1, figsize=(6, 4.5+2*bool(validation)), layout="constrained")
    for ax, field, label in zip(axes[:2], ("localization","acceptance"), ("Conditional Student-t NLL","Acceptance BCE"), strict=True):
        ax.plot(df.steps, df[field], linewidth=1.)
        ax.set(xlabel="Optimizer steps", ylabel=label)
    if validation:
        for arm in ("initial","uniform","learned"):
            axes[2].plot([r["epoch"] for r in validation], [r["auc"][arm][0] for r in validation], label=arm)
        axes[2].set(xlabel="Completed epoch", ylabel="Validation pose AUC@5° (%)")
        axes[2].legend()
    fig.savefig(OUT/"training-curve.png", dpi=150)
    plt.close(fig)
    print(rows[-1])


def teacher():
    run = STORE/"validation-xfeat-dense-targets-5090"
    pairs = np.load(PLAN/"validation.npy")
    names = json.loads((PLAN/"images.json").read_text())
    scores = json.loads((run/"scores.json").read_text())
    assert scores["pairs"] == len(pairs) == 4400
    rows = []
    for i, ids in enumerate(pairs):
        rec = json.loads((run/f"{i:04d}.json").read_text())
        assert rec["ids"] == ids.tolist()
        rows.append(dict(i=i, scene=names[ids[0]][0].split("/")[0], **rec["errors"],
                         **{k:v for k,v in rec.items() if k not in ("errors","ids")}))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"target-replacement-pairs.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    report = []
    for scene, g in [("all",df), *df.groupby("scene")]:
        for arm in scores["scores"]:
            values = [100*auc(g[arm].fillna(90.), k) for k in (5,10,20)]
            if scene == "all":
                np.testing.assert_allclose(values, scores["scores"][arm]["auc"])
            report.append(dict(scene=scene, method=arm, pairs=len(g), failures=g[arm].isna().sum(),
                               **dict(zip(("auc5","auc10","auc20"), values, strict=True))))
    table = pd.DataFrame(report)
    table.to_csv(OUT/"target-replacement.csv", index=False)
    freeze(OUT/"target-replacement-config.json", json.loads((run/"config.json").read_text()))
    print(table[table.scene=="all"].to_string(index=False))


def monitor():
    pairs = np.load(PLAN/"validation.npy")
    names = json.loads((PLAN/"images.json").read_text())
    scores = json.loads((MONITOR/"scores.json").read_text())
    rows = []
    assert len(pairs) == scores["pairs"] == 4400
    for i, ids in enumerate(pairs):
        rec = json.loads((MONITOR/f"{i:04d}.json").read_text())
        assert rec["ids"] == ids.tolist()
        rows.append(dict(i=i, scene=names[ids[0]][0].split("/")[0], a=int(ids[0]), b=int(ids[1]),
                         n_affine=rec["n_affine"], n_xfeat=rec["n_xfeat"], **rec["errors"]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"monitor-pairs.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    arms = sorted(scores["scores"])
    errors = df[arms].fillna(90.).to_numpy().T
    v = np.stack([100*auc(errors, k) for k in (5, 10, 20)], axis=1)
    for row, arm in zip(v, arms):
        np.testing.assert_allclose(row, scores["scores"][arm]["auc"])
    table = pd.DataFrame(v, index=arms, columns=["auc5","auc10","auc20"])
    table["pairs"] = len(pairs)
    table["failures"] = [df[arm].isna().sum() for arm in arms]
    table.to_csv(OUT/"monitor-auc.csv", index_label="arm")
    groups = list(df.groupby("scene").indices.values())
    assert len(groups) == 16
    rng = np.random.default_rng(20261209)
    boot = []
    for _ in range(2000):
        subset = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        boot.append(100*auc(errors[:, subset], 5))
    boot = np.array(boot)
    effects = []
    for family in ("affine","xfeat"):
        a, b, c = [arms.index(f"{family}_{s}") for s in ("initial","uniform","learned")]
        for x, y in ((b, a), (c, b)):
            lo, hi = np.percentile(boot[:, x]-boot[:, y], (2.5, 97.5))
            effects.append(dict(arm=arms[x], reference=arms[y], delta_auc5=v[x, 0]-v[y, 0], low=lo, high=hi))
    pd.DataFrame(effects).to_csv(OUT/"monitor-effects.csv", index=False)
    print(table.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["native","native-scan","curves","monitor","teacher"])
    {"native":native, "native-scan":native_scan, "curves":curves, "monitor":monitor, "teacher":teacher}[parser.parse_args().mode]()
