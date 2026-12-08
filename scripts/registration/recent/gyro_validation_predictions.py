"""Recover per-example gyro validation predictions from each frozen best checkpoint."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from learn_tracks import TrackWeights, geometry, losses, prepare_record


def main(args):
    ids = json.loads(args.split.read_text())["validation"]
    if len(set(ids)) != 1000:
        raise ValueError("Invalid validation split")
    items = {}
    shape = None
    for i in ids:
        with np.load(args.cache / f"{i:05}.npz") as d:
            current = (int(d["height"]), int(d["width"]))
            if shape is not None and current != shape:
                raise ValueError(current)
            shape = current
            items[i] = dict(**prepare_record(d), target=torch.from_numpy(d["target"]))
    query, reg = geometry(*shape)
    models = {name: TrackWeights(name) for name in ("rank", "reverse_rank", "uniform")}
    for path in args.runs:
        state = torch.load(path / "best.pt", weights_only=True, map_location="cpu")
        cfg = json.loads((path / "config.json").read_text())
        if cfg["validation"] != ids or cfg["smoke"]:
            raise ValueError(path)
        learned = TrackWeights(state["mode"])
        learned.load_state_dict(state["model"], strict=True)
        models[path.name] = learned
    with args.output.open("w") as f:
        w = csv.writer(f)
        w.writerow(["id", "block", "method", "gyro_epe"])
        for name, m in models.items():
            predictions = torch.cat(
                [
                    losses(m.eval(), items, ids[j : j + 16], query, reg, "cpu")
                    for j in range(0, len(ids), 16)
                ]
            ).numpy()
            if not np.isfinite(predictions).all():
                raise ValueError(name)
            for i, e in zip(ids, predictions):
                w.writerow([i, i // 100, name, float(e)])
            print(name, predictions.mean(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--cache", type=Path, default=Path("outputs/ghof-tracks-camflow-v1"))
    p.add_argument(
        "--split", type=Path, default=Path("results/camflow_gyro_adapt/split.json")
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(3)
    with torch.inference_mode():
        main(args)
