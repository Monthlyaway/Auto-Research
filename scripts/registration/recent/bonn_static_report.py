"""Summarize the static-scene marker, clock and shutter checks on the Bonn RGB-D sensor."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tum_row_time import DURATIONS

SEQS = ("static_close_far", "static")
PAIR = ["sequence", "source", "target"]


def interval(d):
    """Circular moving-block interval for paired differences in one recording."""
    rng = np.random.default_rng(2309)
    d = np.asarray(d)
    n = len(d)
    samples = []
    for _ in range(50):
        start = rng.integers(n, size=(100, (n + 11) // 12))
        idx = ((start[:, :, None] + np.arange(12)) % n).reshape(100, -1)[:, :n]
        samples.extend(d[idx].mean(1))
    return np.quantile(samples, [0.025, 0.975])


def stats(method, baseline, a, b):
    delta = a - b
    lo, hi = interval(delta)
    return dict(method=method, baseline=baseline, pairs=len(a), error=a.mean(),
                base_error=b.mean(), change=delta.mean(), lo=lo, hi=hi, wins=(delta < 0).sum())


def check(d, keys, count):
    if d.groupby(keys)[count].nunique().ne(1).any() or not np.isfinite(d[count]).all():
        raise ValueError("Unequal support")


def report(root, out):
    out.mkdir(parents=True, exist_ok=True)
    radii = pd.concat(pd.read_csv(root / "bonn-row-time-v2" / (s+".csv")) for s in SEQS)
    check(radii, PAIR+["zone"], "n")
    wide = radii.pivot(index=PAIR+["zone"], columns="readout_ms", values="median_px").sort_index()
    if set(wide.columns) != set(DURATIONS) or not np.isfinite(wide).all().all():
        raise ValueError("Unpaired shutter comparison")
    means = wide.groupby(level=["sequence","zone"]).mean()
    fit = means.loc[(SEQS[0],"all")]
    choice = int(min(DURATIONS, key=lambda k:(fit[k], abs(k))))
    summary = []
    for (seq, zone), group in wide.groupby(level=["sequence","zone"]):
        for k in sorted({choice, 24}):
            summary.append(dict(sequence=seq, zone=zone, split="calibration" if seq==SEQS[0] else "holdout",
                                kind="readout_ms", **stats(k, 0, group[k], group[0])))
    hand = pd.concat(pd.read_csv(root / "bonn-handeye-v2" / (s+".csv")) for s in SEQS)
    check(hand, PAIR, "tracks")
    handwide = hand.pivot(index=PAIR+["split"], columns="method", values="median").sort_index()
    if not np.isfinite(handwide).all().all():
        raise ValueError("Unpaired hand-eye comparison")
    dates = pd.concat(pd.read_csv(root / f"bonn-calibration-v2-{s}.csv") for s in SEQS)
    dates.sequence = dates.sequence.str.removeprefix("rgbd_bonn_")
    check(dates, PAIR, "tracks")
    dw = dates.pivot(index=PAIR, columns=["convention","offset_ms"], values="median").sort_index()
    np.testing.assert_allclose(handwide["published"].droplevel("split").sort_index(),
                               dw[("published", 0)], rtol=0, atol=1e-7)
    if not handwide.index.droplevel("split").sort_values().equals(dw.index) or not np.isfinite(dw).all().all():
        raise ValueError("Timestamp/hand-eye pair mismatch")
    for (seq, split), group in handwide.groupby(level=["sequence", "split"]):
        for m in group.columns.drop("published"):
            summary.append(dict(sequence=seq, zone="all", split=split, kind="handeye",
                                **stats(m, "published", group[m], group.published)))
    cfg = json.loads((root / "bonn-handeye-v2/fit.json").read_text())
    cfg["row_readout_ms"] = choice
    cfg["clock_offset_ms"] = 0
    (out / "fit.json").write_text(json.dumps(cfg, indent=2)+"\n")
    means.to_csv(out/"durations.csv")
    dw.groupby(level="sequence").mean().T.to_csv(out/"timing.csv")
    s = pd.DataFrame(summary)
    s.to_csv(out/"contrasts.csv", index=False)
    for name,d in [("row_time",radii),("handeye",hand),("timing",dates)]:
        d.to_csv(out/(name+"_pairs.csv.gz"), index=False, compression={"method":"gzip","mtime":0})
    fig, axes = plt.subplots(1,2,figsize=(8,3), layout="constrained")
    for ax, seq in zip(axes, SEQS):
        for zone in ("all","middle_rows","outer_rows"):
            v=means.loc[(seq,zone)].sort_index()
            ax.plot(v.index, v-v[0], "o-", ms=3, label=zone.replace("_"," "))
        ax.axhline(0, color=".6", lw=.8)
        ax.set(title=seq.replace("_"," "), xlabel="Bottom minus top exposure (ms)")
    axes[0].set_ylabel("Change in track error (px)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(out/"readout.png", dpi=160)
    print(s.query('zone=="all"').round(4).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs/bonn-static-checks"))
    p.add_argument("--output", type=Path, default=Path("results/bonn_static"))
    a=p.parse_args()
    report(a.root,a.output)
