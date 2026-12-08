"""Report same-support camera-field candidates and target-aware bounds on TUM."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tum import SPLITS

KEYS = ["sequence", "source", "target"]
OBS = ["disparity", "dense", "plane", "synthetic"]
ORACLES = ["pair_vertex", "dense_disparity_segment", "pixel_hull"]


def report(root, output):
    meta = json.loads((root / "config.json").read_text())
    if meta["smoke"] or meta["split"] != "dev" or meta["sequences"] != SPLITS["dev"]:
        raise ValueError(root)
    evidence = []
    frames = {}
    for seq in SPLITS["dev"]:
        folder = root / seq
        rows = pd.read_csv(folder / "pairs.csv")
        hashes = json.loads((folder / "fingerprints.json").read_text())
        keys = {f"{i}-{j}.npz" for i, j in zip(rows.source, rows.target)}
        if rows.sequence.unique().tolist() != [seq] or keys != set(hashes):
            raise ValueError(seq)
        evidence.append(rows)
        for pair in hashes.values():
            for digest in pair:
                if frames.setdefault(digest, seq) != seq:
                    raise ValueError("Shared RGB frame across development recordings")
    df = pd.concat(evidence).set_index(KEYS).sort_index()
    prior = pd.read_csv("results/tum_relative_depth_dev/pairs_4090d.csv.gz")
    prior = prior.query('method == "sea_pred"').set_index(KEYS).sort_index()
    if len(df) != 892 or not df.index.is_unique or not df.index.equals(prior.index):
        raise ValueError("Incomplete replay")
    cols = ["points", "visible_points", "source_time", "target_time"]
    np.testing.assert_allclose(df[cols], prior[cols], atol=1e-7, rtol=0)
    if not np.isfinite(df[OBS + ORACLES]).all().all():
        raise ValueError("Nonfinite EPE")
    for m in OBS + ORACLES[:-1]:
        if (df["pixel_hull"] > df[m] + 1e-5).any():
            raise ValueError(m)
    delta = df.disparity - prior.epe
    seq = df[OBS + ORACLES].groupby(level="sequence").mean()
    macro = seq.mean()
    draw = np.random.default_rng(23).integers(len(seq), size=(5000, len(seq)))
    stats = []
    for name in OBS + ORACLES:
        d = (seq[name] - seq.disparity).to_numpy()
        lo, hi = np.quantile(d[draw].mean(axis=1), [0.025, 0.975])
        stats.append(dict(method=name, macro_epe=macro[name], change=d.mean(),
                          lo=lo, hi=hi, recordings_improved=(d < 0).sum()))
    output.mkdir(parents=True, exist_ok=True)
    seq.to_csv(output / "recordings.csv")
    pd.DataFrame(stats).to_csv(output / "summary.csv", index=False)
    df.to_csv(output / "pairs_5090.csv.gz", compression={"method": "gzip", "mtime": 0})
    info = dict(cache=meta, pairs=len(df), valid_points=int(df.points.sum()),
                candidate_fallbacks=int(df.fallback.sum()), distinct_frames=len(frames),
                cross_device_replay_max_abs=float(delta.abs().max()),
                cross_device_replay_macro=float(delta.groupby(level="sequence").mean().mean()),
                frame_map_sha=sha256(json.dumps(frames, sort_keys=True).encode()).hexdigest())
    (output / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    for i, (name, label) in enumerate([("synthetic", "Frozen synthetic model"),
                                       ("pair_vertex", "Best candidate per pair"),
                                       ("pixel_hull", "Best mixture per pixel")]):
        ax.barh(np.arange(len(seq)) + (i - 1) * 0.22, seq[name] - seq.disparity,
                height=0.21, label=label)
    ax.set(yticks=np.arange(len(seq)), yticklabels=[s.replace("_", " ") for s in seq.index],
           xlabel="Change from disparity EPE (px)")
    ax.axvline(0, color="black", lw=0.8)
    ax.legend(fontsize=8)
    fig.savefig(output / "headroom.png", dpi=160)
    print(pd.DataFrame(stats).round(5).to_string(index=False))
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/tum-disparity-cache/dev"))
    parser.add_argument("--output", type=Path, default=Path("results/tum_candidate_oracle_dev"))
    args = parser.parse_args()
    report(args.root, args.output)
