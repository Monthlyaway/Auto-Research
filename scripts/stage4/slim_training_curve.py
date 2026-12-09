"""Record only persisted optimizer states, then plot observed training and validation curves."""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
import time

import torch

from slim_plan import STORE, save_json


RUN = STORE / "refiner-affineloma-seed66"
HISTORY = RUN / "checkpoint-metrics"
RESULTS = Path("results/stage4_slim")


def collect():
    HISTORY.mkdir(exist_ok=True)
    last = RUN / "last.pt"
    previous = None
    while True:
        stat = last.stat()
        signature = (stat.st_ino, stat.st_mtime_ns)
        if signature != previous:
            with last.open("rb") as stream:
                blob = stream.read()
            state = torch.load(io.BytesIO(blob), weights_only=False, map_location="cpu")
            epoch, cursor, step, draws, labeled = state["progress"]
            adm = [float(s["step"]) for s in state["optimizer"]["state"].values()]
            assert adm and max(adm) <= step
            record = dict(epoch_index=epoch, cursor=cursor, optimizer_steps=step, draws=draws,
                          labeled=labeled, epoch_totals=state["totals"].tolist(),
                          lr=state["optimizer"]["param_groups"][0]["lr"],
                          adam_min=min(adm), adam_max=max(adm), checkpoint_sha256=sha256(blob).hexdigest(),
                          recorded_utc=datetime.now(timezone.utc).isoformat())
            target = HISTORY / f"{step:06}-{epoch:02}-{cursor:05}.json"
            if not target.exists():
                save_json(target, record)
                print("persisted", step, draws, labeled, flush=True)
            previous = signature
        if (RUN / "complete").is_file() and state["progress"][0] == 19:
            return
        time.sleep(10)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    samples = [json.loads(p.read_text()) for p in sorted(HISTORY.glob("*.json"))]
    if not samples:
        raise RuntimeError("No persisted checkpoints recorded")
    intervals, previous = [], {}
    for s in samples:
        if not s["cursor"]:
            continue
        epoch = s["epoch_index"]
        totals = s["epoch_totals"]
        old, start = previous.get(epoch, ([0]*5, epoch*6134))
        diff = [v-u for v, u in zip(totals, old, strict=True)]
        assert s["optimizer_steps"] > start and diff[4] >= 0
        previous[epoch] = (totals, s["optimizer_steps"])
        if diff[4]:
            intervals.append(dict(epoch=epoch+1, from_step_exclusive=start, through_step=s["optimizer_steps"],
                                  draws=s["draws"], supervised_pairs=int(diff[4]), valid_points=int(diff[2]),
                                  positives=int(diff[3]), location_loss=diff[0]/diff[4], gate_bce=diff[1]/diff[4],
                                  checkpoint_sha256=s["checkpoint_sha256"]))
    with (RESULTS/"training-intervals.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(intervals[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(intervals)
    curves = RUN/"curves.json"
    validation = json.loads(curves.read_text()) if curves.exists() else []
    n = 3 if validation else 2
    fig, axes = plt.subplots(n, 1, figsize=(7, n*2.2), layout="constrained")
    for ax, field, ylabel in zip(axes[:2], ("location_loss","gate_bce"), ("Localization loss","Acceptance BCE"), strict=True):
        for row in intervals:
            ax.hlines(row[field], row["from_step_exclusive"], row["through_step"], linewidth=2)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Optimizer updates (interval means)")
    if validation:
        save_json(RESULTS/"validation-curve.json", validation)
        for k in (5, 10, 20):
            axes[2].plot([v["epoch"] for v in validation], [v[f"auc{k}"] for v in validation],
                         marker="o", label=f"AUC at {k}°")
        axes[2].set(xlabel="Completed epoch", ylabel="Validation pose AUC (%)")
        axes[2].legend()
    fig.savefig(RESULTS/"training-curve.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("collect", "plot"))
    if parser.parse_args().mode == "collect":
        collect()
    else:
        plot()
