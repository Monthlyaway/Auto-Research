"""Compare global training and local RGB selection with the same three candidates."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from tum import SPLITS

GLOBAL = "disparity_global-23"
LOCAL = "disparity-89"
GZIP = {"method": "gzip", "mtime": 0}


def compare(scores, dataset, subset, pairs):
    if not np.isfinite(scores).all().all():
        raise ValueError((dataset, subset))
    draw = np.random.default_rng(2309).integers(len(scores), size=(5000, len(scores)))
    for name, base in [
        (LOCAL, GLOBAL),
        (GLOBAL, "disparity"),
        (LOCAL, "disparity"),
        (GLOBAL, "plane"),
    ]:
        delta = (scores[name] - scores[base]).to_numpy()
        lo, hi = np.quantile(delta[draw].mean(1), [0.025, 0.975])
        yield dict(
            dataset=dataset,
            subset=subset,
            pairs=pairs,
            scenes=len(delta),
            method=name,
            comparator=base,
            epe=scores[name].mean(),
            base=scores[base].mean(),
            change=delta.mean(),
            lo=lo,
            hi=hi,
            wins=int((delta < 0).sum()),
        )


def report(root, out):
    model = root / GLOBAL
    cfg = json.loads((model / "config.json").read_text())
    ref = json.loads(Path("results/movi_disparity_tum/configs.json").read_text())[LOCAL]
    for key in [
        "train_scenes",
        "validation_scenes",
        "batch",
        "epochs",
        "lr",
        "weight_decay",
    ]:
        if cfg[key] != ref[key]:
            raise ValueError(key)
    curve = pd.read_csv(model / "curve.csv")
    best = torch.load(model / "best.pt", map_location="cpu", weights_only=True)
    last = torch.load(model / "latest.pt", map_location="cpu", weights_only=True)
    if (
        cfg["parameters"] != 3
        or cfg["mode"] != "triangle_scalar"
        or cfg["smoke"]
        or len(curve) != 30
        or best["epoch"] != int(curve.loc[curve.val_epe.idxmin(), "epoch"])
        or not np.isclose(best["val_epe"], curve.val_epe.min())
        or {int(v["step"]) for v in last["optimizer"]["state"].values()} != {4590}
    ):
        raise ValueError("Incomplete global fit")
    evidence = dict(
        best_epoch=best["epoch"],
        val_epe=best["val_epe"],
        updates=4590,
        train_validation_seconds=curve.train_validation_seconds.sum(),
        weights=dict(
            zip(
                ["dense", "plane", "disparity"],
                best["model"]["logit"].ravel().softmax(0).tolist(),
            )
        ),
        sha256={
            n: sha256((model / n).read_bytes()).hexdigest()
            for n in ["best.pt", "latest.pt"]
        },
    )
    out.mkdir(exist_ok=True, parents=True)
    for n in ["curve.csv", "config.json"]:
        shutil.copyfile(model / n, out / n)
    (out / "checkpoint.json").write_text(json.dumps(evidence, indent=2) + "\n")
    cols = ["scene", "subset"]
    data = pd.read_csv(root / "test.csv", dtype={"scene": str})
    official = pd.read_csv(
        "results/movi_disparity_test/scenes.csv.gz", dtype={"scene": str}
    )
    table = data.pivot(index=cols, columns="method", values="epe")
    ref = official.pivot(index=cols, columns="method", values="epe")
    if (
        not table.index.equals(ref.index)
        or len(table) != 999 * 3
        or data.groupby(cols).pairs.nunique().ne(1).any()
    ):
        raise ValueError("Test scene set")
    for k in [LOCAL, "plane", "dense"]:
        np.testing.assert_allclose(
            table[k], ref[k], atol=1e-6, rtol=1e-6, equal_nan=True
        )
    table["disparity"] = ref.disparity
    table["pairs"] = data.groupby(cols).pairs.first()
    table[[LOCAL, GLOBAL, "disparity", "plane", "pairs"]].to_csv(
        out / "test_scenes.csv.gz", compression=GZIP
    )
    rows = []
    real = []
    for sub, g in table.groupby(level="subset"):
        valid = g[g.pairs > 0]
        rows.extend(compare(valid, "MOVi-E", sub, valid.pairs.sum()))
    for split, n in [("test", 2313), ("control", 345)]:
        df = pd.concat(
            pd.read_csv(root / ("tum-" + split) / (seq + ".csv"))
            for seq in SPLITS[split]
        )
        keys = ["sequence", "source", "target"]
        obs = df.pivot(index=keys, columns="method", values="epe")
        old = pd.read_csv("results/movi_disparity_tum/pairs_4090d.csv.gz").query(
            "split==@split"
        )
        plane = (
            pd.read_csv(f"results/tum_relative_depth_{split}/pairs_4090d.csv.gz")
            .query('method=="sea_plane"')
            .set_index(keys)
            .sort_index()
        )
        matched = old.pivot(index=keys, columns="method", values="epe")
        if (
            len(obs) != n
            or not obs.index.equals(matched.index)
            or not obs.index.equals(plane.index)
        ):
            raise ValueError(split)
        fields = ["source_time", "target_time", "points", "visible_points"]
        if df.groupby(keys)[fields].nunique().ne(1).any().any():
            raise ValueError("Mismatched global support")
        np.testing.assert_allclose(
            df.groupby(keys).first()[fields], plane[fields], atol=1e-7, rtol=0
        )
        np.testing.assert_allclose(
            obs.disparity, matched.disparity, atol=1e-6, rtol=1e-6
        )
        obs[LOCAL] = matched[LOCAL]
        obs["plane"] = plane.epe
        rows.extend(
            compare(obs.groupby(level="sequence").mean(), "TUM " + split, "all", n)
        )
        real.append(df.assign(split=split))
    pd.concat(real).to_csv(
        out / "tum_pairs_4090d.csv.gz", index=False, compression=GZIP
    )
    s = pd.DataFrame(rows)
    s.to_csv(out / "summary.csv", index=False)
    s = s[(s.method == LOCAL) & (s.comparator == GLOBAL) & (s.subset == "all")]
    fig, ax = plt.subplots(figsize=(6.1, 2.4), layout="constrained")
    ax.errorbar(
        s.change,
        s.dataset,
        xerr=np.stack((s.change - s.lo, s.hi - s.change)),
        fmt="o",
        capsize=3,
    )
    ax.axvline(0, color=".5", lw=1)
    ax.set_xlabel("Spatial minus global mixture, camera EPE (px)")
    fig.savefig(out / "comparison.png", dpi=170)
    print(evidence)
    print(pd.DataFrame(rows).query('subset=="all"').round(5).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs/movi-disparity-global"))
    p.add_argument("--output", type=Path, default=Path("results/movi_disparity_global"))
    a = p.parse_args()
    report(a.root, a.output)
