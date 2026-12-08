"""Score constant-rate and independent-endpoint motion equations on identical frame pairs."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc
from rsvi_two_frame_report import IDS


def collect(root, mode, sequences):
    fit, lm = {
        "release": ("rsvi-fit-bearings", "rsvi-roma-affine-lm"),
        "duration": ("rsvi-fit-duration", "rsvi-duration/rsvi-duration-affine-lm"),
        "romav2": ("rsvi-fit-romav2", "rsvi-romav2-affine-lm"),
    }[mode]
    rows, configs = [], {}
    for seq in sequences:
        for gap in (10, 20):
            tag = f"seq{seq}/cam1/stride{gap}"
            folder = root / f"rsvi-constant-rate-{mode}" / tag
            cfg = json.loads((folder / "config.json").read_text())
            parent = root / fit / tag
            official = root / lm / tag / "MAGSAC"
            parent_cfg, official_cfg = [json.loads((d / "config.json").read_text()) for d in (parent, official)]
            pairs = cfg["extractor"]["pairs"]
            assert len(pairs) == len(set(map(tuple, pairs))) == 100
            assert parent_cfg["extractor"]["pairs"] == official_cfg["extractor"]["pairs"] == pairs
            configs[tag] = dict(constant=cfg, endpoint=parent_cfg, affine_lm=official_cfg)
            for i, ids in enumerate(pairs):
                key = (seq, "cam1", gap, i, *[int(s.split("_")[1]) for s in ids])
                new = json.loads((folder / f"{i:03d}.json").read_text())
                records = new["fits"]
                assert {v["method"] for v in records} == {"uniform_symmetric", "rate_symmetric", "uniform_cauchy", "rate_cauchy"}
                for v in records:
                    v.update(new["diagnostic"])
                old = json.loads((parent / f"{i:03d}.json").read_text())
                records += [v for v in old if v["method"] in ("physical", "pose_only", "permuted")]
                raw = json.loads((official / f"{i:03d}-ac_rs_7direct.json").read_text())
                truth = raw["physical_time"]
                records.append(dict(**{k:raw[k] for k in IDS}, method="7ac_affine_lm", truth_available=truth is not None,
                                    rotation=truth["rotation"] if truth else 180., translation_axis=truth["translation_axis"] if truth else 180.,
                                    model=raw["model"], valid=raw["valid"], ms=raw["solver_ms"], initial_solver_ms=0.,
                                    match_ms=raw["match_ms"], match_gpu=raw["gpu"], n_acs=raw["n_acs"]))
                assert len({v["method"] for v in records}) == len(records) == 8
                assert len({(v["n_acs"], v["truth_available"], v["match_gpu"]) for v in records}) == 1
                for v in records:
                    assert tuple(v[k] for k in IDS) == key
                    for col in ("model", "omega"):
                        if col in v:
                            v[col] = json.dumps(v[col])
                    v["pipeline_ms"] = v["match_ms"] + v["initial_solver_ms"] + v["ms"]
                rows.extend(records)
    return pd.DataFrame(rows), configs


def report(a):
    data, configs = collect(a.root, a.mode, a.sequences)
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    assert np.isfinite(data[["rotation", "translation_axis"]]).all().all()
    data["angle"] = data[["rotation", "translation_axis"]].max(axis=1)
    data.to_csv(out/"pairs.csv.gz", index=False, compression={"method":"gzip", "mtime":0})
    (out/"configs.json").write_text(json.dumps(configs, indent=2)+"\n")
    cells = []
    for (seq, gap, method), group in data.groupby(["sequence", "stride", "method"]):
        scored = group[group.truth_available]
        cells.append(dict(sequence=seq, stride=gap, method=method, selected=len(group), scored=len(scored),
                          failures=int((~scored.valid).sum()), fallbacks=int(group.fallback.eq(True).sum()),
                          median_rotation=scored.rotation.median(), median_axis=scored.translation_axis.median(),
                          **{f"auc{k}":auc(scored.angle, k) for k in (5,10,20)}))
    scores = pd.DataFrame(cells)
    scores.to_csv(out/"scores.csv", index=False)
    contrasts = []
    for k in (5,10,20):
        w = scores.groupby(["sequence","method"])[f"auc{k}"].mean().unstack()
        for test, ref in [
            ("physical","7ac_affine_lm"), ("physical","rate_symmetric"), ("physical","rate_cauchy"),
            ("physical","pose_only"), ("physical","permuted"), ("rate_symmetric","uniform_symmetric"),
            ("rate_cauchy","uniform_cauchy"), ("uniform_cauchy","pose_only"),
        ]:
            delta = w[test] - w[ref]
            ci = [np.nan, np.nan]
            if len(w) > 1:
                draws = np.random.default_rng(248).integers(len(w),size=(5000,len(w)))
                ci = np.quantile(delta.to_numpy()[draws].mean(1), [.025,.975])
            contrasts.append(dict(threshold=k, method=test, baseline=ref, auc=w[test].mean(), base_auc=w[ref].mean(),
                                  change=delta.mean(), lo=ci[0], hi=ci[1], wins=int((delta>0).sum()), recordings=len(w)))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv", index=False)
    data.groupby(["method","match_gpu"]).agg(pairs=("pair","size"), match_ms=("match_ms","median"),
        initial_ms=("initial_solver_ms","median"), fit_ms=("ms","median"), pipeline_ms=("pipeline_ms","median"),
        support=("support","median"), composition_error=("composition_error","max")).to_csv(out/"timing.csv")
    w = scores.groupby(["sequence","method"]).auc5.mean().unstack()
    names = ["7ac_affine_lm","uniform_symmetric","rate_symmetric","rate_cauchy","physical"]
    fig, ax = plt.subplots(figsize=(max(6,.8*len(w)),3.4), layout="constrained")
    w[names].plot.bar(ax=ax,rot=0)
    ax.set(xlabel="TUM-RSVI recording",ylabel="Pose AUC@5°",ylim=(0,1))
    ax.legend(fontsize=7,ncol=3)
    fig.savefig(out/"pose.png", dpi=160)
    print(w.round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--mode", choices=("release","duration","romav2"), required=True)
    parser.add_argument("--sequences", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(parser.parse_args())
