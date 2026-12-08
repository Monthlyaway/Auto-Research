"""Measure attainable correction on gyro validation under alternative permissions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from learn_tracks import TrackWeights, geometry, padded, prepare_record


class PerExampleGains(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.gains = nn.Parameter(torch.zeros(*shape, 1))

    def forward(self, features):
        return self.gains


def oracle_batch(paths, steps):
    records = []
    target = []
    shapes = set()
    for p in paths:
        with np.load(p) as d:
            records.append(prepare_record(d))
            target.append(torch.from_numpy(d["target"]))
            shapes.add((int(d["height"]), int(d["width"])))
    if len(shapes) != 1:
        raise ValueError(shapes)
    q, reg = geometry(*shapes.pop())
    y = torch.stack(target)
    r = padded(records, "cpu")

    def error(c):
        return torch.linalg.vector_norm(
            torch.einsum("ncj,bj->bnc", q, c) - y, dim=2
        ).mean(1)

    zero = y.norm(dim=-1).mean(1)
    rank = error(TrackWeights("rank")(r, reg))
    reverse = error(TrackWeights("reverse_rank")(r, reg))
    # Fit the same eight basis coefficients directly to all sensor grid labels.
    design = q.reshape(-1, 8).double()
    coeff = torch.linalg.lstsq(design, y.double().flatten(1).T).solution.T
    for _ in range(12):
        residual = torch.einsum("ncj,bj->bnc", q.double(), coeff) - y
        weight = residual.norm(dim=-1).clamp_min(0.001).reciprocal()
        lhs = torch.einsum("bq,qci,qcj->bij", weight, q.double(), q.double())
        rhs = torch.einsum("bq,qci,bqc->bi", weight, q.double(), y.double())
        coeff = torch.linalg.solve(lhs, rhs.unsqueeze(-1)).squeeze(-1)
    basis = error(coeff.float())
    # Give each valid track its own parameter, leaving the deployed fit unchanged.
    model = TrackWeights("point")
    model.net = PerExampleGains(r["valid"].shape)
    optim = torch.optim.Adam(model.net.parameters(), lr=0.25)
    best = rank.clone()
    for it in range(steps + 1):
        loss = error(model(r, reg))
        best = torch.minimum(best, loss.detach())
        if it < steps:
            optim.zero_grad(set_to_none=True)
            loss.sum().backward()
            optim.step()
    result = torch.stack([zero, rank, reverse, best, basis], dim=1).detach().numpy()
    if not np.isfinite(result).all():
        raise ValueError(paths)
    for path, values, n in zip(paths, result, r["valid"].sum(1)):
        yield dict(
            id=int(path.stem),
            tracks=int(n),
            **dict(
                zip(
                    [
                        "released",
                        "rank",
                        "reverse_rank",
                        "weight_oracle",
                        "basis_oracle",
                    ],
                    map(float, values),
                )
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("outputs/ghof-tracks-camflow-v1"))
    p.add_argument(
        "--split", type=Path, default=Path("results/camflow_gyro_adapt/split.json")
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(3)
    if args.smoke:
        paths = sorted(args.cache.glob("*.npz"))[:4]
        if len(paths) != 4:
            raise ValueError("Need four smoke records")
    else:
        ids = json.loads(args.split.read_text())["validation"]
        if len(ids) != 1000:
            raise ValueError("Expected the frozen 1000-pair validation partition")
        paths = [args.cache / f"{i:05}.npz" for i in ids]
    tmp = args.output.with_suffix(".partial.csv")
    with tmp.open("w") as f:
        writer = None
        for j in range(0, len(paths), 8):
            for row in oracle_batch(paths[j : j + 8], 4 if args.smoke else 60):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
            if j % 80 == 0:
                f.flush()
                print("Validation oracle", j, flush=True)
    tmp.replace(args.output)
