"""Select the readout on the first recording, then apply it to the second recording."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tum_row_time import DURATIONS, SEQUENCES


def report(root, out):
    d = pd.concat(pd.read_csv(root / (s + ".csv")) for s in SEQUENCES)
    ix = ["sequence", "zone", "source", "target"]
    p = d.pivot(index=ix, columns="readout_ms", values="median_px")
    if (
        set(p.columns) != set(DURATIONS)
        or not np.isfinite(p).all().all()
        or d.groupby(ix).n.nunique().ne(1).any()
    ):
        raise ValueError("Unpaired readout comparisons")
    avg = p.groupby(level=["sequence", "zone"]).mean()
    train = avg.loc[(SEQUENCES[0], "all")]
    selected = min(DURATIONS, key=lambda ms: (train[ms], abs(ms)))
    summaries = []
    for (seq, zone), v in p.groupby(level=["sequence", "zone"]):
        v = v.sort_index()
        delta = (v[selected] - v[0]).to_numpy()
        # Resample circular blocks of 12 consecutive eligible pairs, within each
        # recording. These intervals describe temporal variability in one recording.
        rng = np.random.default_rng(2309)
        starts = rng.integers(len(v), size=(5000, int(np.ceil(len(v) / 12))))
        indices = ((starts[:, :, None] + np.arange(12)) % len(v)).reshape(5000, -1)[
            :, : len(v)
        ]
        lo, hi = np.quantile(delta[indices].mean(1), [0.025, 0.975])
        summaries.append(
            dict(
                sequence=seq,
                role="fit" if seq == SEQUENCES[0] else "validation",
                zone=zone,
                readout_ms=selected,
                pairs=len(v),
                published=v[0].mean(),
                fitted=v[selected].mean(),
                change=delta.mean(),
                block12_lo=lo,
                block12_hi=hi,
                wins=(delta < 0).sum(),
            )
        )
    out.mkdir(parents=True, exist_ok=True)
    s = pd.DataFrame(summaries)
    s.to_csv(out / "summary.csv", index=False)
    d.to_csv(
        out / "pairs.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    avg.to_csv(out / "durations.csv")
    fig, ax = plt.subplots(figsize=(6.3, 3.3), layout="constrained")
    for seq in SEQUENCES:
        v = avg.loc[(seq, "all")].sort_index()
        ax.plot(v.index, v, "o-", label=seq)
    ax.axvline(selected, color=".55", linewidth=0.8)
    ax.set(
        xlabel="Bottom row minus top row exposure time (ms)",
        ylabel="Mean per-pair median track error (px)",
    )
    ax.legend(frameon=False)
    fig.savefig(out / "readout.png", dpi=160)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs/tum-row-time"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report(a.root, a.output)
