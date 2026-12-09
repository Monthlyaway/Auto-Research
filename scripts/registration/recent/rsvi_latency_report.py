"""Audit all latency replay identities, predictions, timer components and matcher drift."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rsvi_pose_report import auc
from rsvi_two_frame_report import IDS


def report(root, out):
    cfg = json.loads((root/"config.json").read_text())
    methods = cfg["methods"]
    assert int((root/"complete").read_text()) == 100 and len(set(methods)) == 7
    rows = []
    for seq in range(6, 11):
        for gap in (10, 20):
            for i in range(0, 100, 10):
                obj = json.loads((root/f"seq{seq}/cam1/stride{gap}/{i:03d}.json").read_text())
                assert (obj["sequence"], obj["gap"], obj["i"]) == (seq, gap, i)
                stems, times = zip(*(s.split("_") for s in obj["ids"]), strict=True)
                assert set(stems) == {f"seq{seq}"}
                key = dict(zip(IDS, (seq, "cam1", gap, i, *map(int, times)), strict=True))
                assert sorted(r["method"] for r in obj["rows"]) == sorted(methods)
                for rank, row in enumerate(obj["rows"]):
                    rows.append(dict(key, **row, order=rank))
    d = pd.DataFrame(rows)
    assert len(d) == 700 and not d.duplicated(IDS+["method"]).any()
    stages = ["decode_ms", "match_ms", "initial_ms", "revise_ms", "fit_ms"]
    assert (d[stages] >= 0).all().all()
    np.testing.assert_allclose(d.wall_ms, d[stages].sum(axis=1), atol=1e-8, rtol=0)
    d["angle"] = d[["rotation", "translation_axis"]].max(axis=1)
    assert np.isfinite(d.angle).all()
    d["model"] = d.model.map(json.dumps)
    cells = []
    for (seq, gap, name), g in d.groupby(["sequence", "stride", "method"]):
        assert len(g) == 10
        cells.append(dict(sequence=seq, stride=gap, method=name, **{f"auc{k}":auc(g.angle,k) for k in (5,10,20)}))
    scores = pd.DataFrame(cells)
    table = []
    for name, g in d.groupby("method"):
        equal = g.replayed_count & g.max_abs_replayed_coord.eq(0)
        table.append(dict(method=name, gpu=cfg["gpu"], host=cfg["host"], pairs=len(g), failures=int((~g.valid).sum()),
                          count_matches=int(g.replayed_count.sum()), exact_coordinates=int(equal.sum()),
                          max_normalized_coord_delta=g.max_abs_replayed_coord.max(),
                          replay_auc5=scores.loc[scores.method==name,"auc5"].mean(),
                          **{f"{k}_p50":g[k].median() for k in [*stages,"wall_ms"]}, wall_ms_p90=g.wall_ms.quantile(.9)))
    out.mkdir(parents=True, exist_ok=True)
    (out/"config.json").write_text(json.dumps(cfg, indent=2)+"\n")
    d.to_csv(out/"pairs.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    scores.to_csv(out/"cells.csv", index=False)
    summary = pd.DataFrame(table)
    summary.to_csv(out/"timing.csv", index=False)
    print(summary[["method","count_matches","exact_coordinates","replay_auc5","wall_ms_p50","wall_ms_p90"]].round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs/rsvi-deployed-latency"))
    p.add_argument("--output", type=Path, default=Path("results/rsvi_deployed_latency"))
    opts = p.parse_args()
    report(opts.root, opts.output)
