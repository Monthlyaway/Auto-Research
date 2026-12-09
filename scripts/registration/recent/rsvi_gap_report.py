"""Score all five native pose trials per anchor, separating recording and gap."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc


def collect(root, sequences):
    records, configs = [], {}
    for seq in sequences:
        folder = root/f"seq{seq}"
        assert int((folder/"complete").read_text()) == 320
        cfg = json.loads((folder/"config.json").read_text())
        configs[seq] = cfg
        manifest = cfg["selection"]["pairs"]
        assert len(manifest) == 320 and len({p["source_ns"] for p in manifest}) == 64
        for i, pair in enumerate(manifest):
            rows = json.loads((folder/f"{i:03d}.json").read_text())
            keys = {(r["method"],r["budget"],r["trial"]) for r in rows}
            fits = ("constant_rate","pose_only","physical")
            expected = {(name,5000,j) for name in (*fits,"native_5pt") for j in range(5)}
            assert len(rows) == 23 and keys == expected | {(name,500,0) for name in fits}
            assert len({r["truth_available"] for r in rows}) == 1
            for r in rows:
                assert (r["sequence"],r["pair"]) == (seq,i) and all(r[k]==v for k,v in pair.items())
                assert np.isfinite([r["rotation"],r["translation_axis"]]).all()
                if not r["valid"] or not r["truth_available"]:
                    assert r["rotation"] == r["translation_axis"] == 180.
                r["model"] = json.dumps(r["model"])
                r["gpu"] = cfg["matcher"]["gpu"]
            records.extend(rows)
    d = pd.DataFrame(records)
    d["angle"] = d[["rotation","translation_axis"]].max(axis=1)
    d["pipeline_ms"] = d.match_ms+d.initial_ms+d.fit_ms
    g = d.groupby(["sequence","source_ns"])
    assert g.gap.nunique().eq(5).all()
    d["all_five_truths"] = g.truth_available.transform("all")
    return d,configs


def summarize(d):
    cells = []
    for (seq,gap), selected in d.groupby(["sequence","gap"]):
        for support, scored in [("available",selected[selected.truth_available]),
                                ("common_anchors",selected[selected.all_five_truths])]:
            for recipe, frame in [("five_trials",scored[scored.budget==5000]),
                                  ("first_trial",scored[scored.trial==0])]:
                for (method,budget), rows in frame.groupby(["method","budget"]):
                    n = rows.pair.nunique()
                    assert len(rows) == (5 if recipe=="five_trials" else 1)*n
                    cells.append(dict(sequence=seq,gap=gap,support=support,recipe=recipe,method=method,budget=budget,
                        pairs=n,excluded=64-n,estimates=len(rows),failures=int((~rows.valid).sum()),
                        baseline_m=rows.baseline_m.median(),interval_s=rows.interval_s.median(),
                        median_rotation=rows.rotation.median(),median_axis=rows.translation_axis.median(),
                        **{f"auc{k}":auc(rows.angle,k) for k in (5,10,20)}))
    return pd.DataFrame(cells)


def report(a):
    d,configs = collect(a.root,a.sequences)
    out = a.output
    out.mkdir(parents=True,exist_ok=True)
    (out/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    s = summarize(d)
    s.to_csv(out/"scores.csv",index=False)
    rows = []
    for (gap,support,recipe), cell in s.groupby(["gap","support","recipe"]):
        cell = cell.assign(label=cell.method+"_"+cell.budget.astype(str))
        for k in (5,10,20):
            w = cell.pivot(index="sequence",columns="label",values=f"auc{k}")
            assert not w.isna().any().any()
            for label in w:
                baselines = ["native_5pt_5000"]
                if label.startswith("physical_"):
                    budget = label.split("_")[-1]
                    baselines.extend([f"pose_only_{budget}",f"constant_rate_{budget}"])
                    if label=="physical_500": baselines.append("physical_5000")
                for base in baselines:
                    delta = (w[label]-w[base]).to_numpy()
                    lo,hi = np.nan,np.nan
                    if len(delta)>1:
                        index = np.random.default_rng(248).integers(len(delta),size=(5000,len(delta)))
                        lo,hi = np.quantile(delta[index].mean(axis=1),[.025,.975])
                    rows.append(dict(gap=gap,support=support,recipe=recipe,threshold=k,method=label,baseline=base,
                                     auc=w[label].mean(),base_auc=w[base].mean(),gain=delta.mean(),lo=lo,hi=hi,
                                     wins=int((delta>0).sum()),recordings=len(delta)))
    contrasts = pd.DataFrame(rows)
    contrasts.to_csv(out/"contrasts.csv",index=False)
    d.groupby(["gpu","gap","method","budget"]).agg(
        estimates=("trial","size"),match_ms=("match_ms","median"),initial_ms=("initial_ms","median"),
        fit_ms=("fit_ms","median"),pipeline_ms=("pipeline_ms","median")).to_csv(out/"timing.csv")
    native = d[(d.method=="native_5pt") & d.truth_available].copy()
    native["status"] = np.where(native.valid, "estimated", native.initializer_failure)
    native.groupby(["sequence","gap","status"]).agg(trials=("trial","size"),baseline_m=("baseline_m","median"),
            inliers=("inliers","median")).to_csv(out/"native_status.csv")
    primary = contrasts.query("threshold==5 and support=='available' and recipe=='five_trials' and baseline=='native_5pt_5000'")
    fig, (ax,fail) = plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
    primary.pivot(index="gap",columns="method",values="auc").plot(ax=ax,marker="o")
    ax.set(xlabel="Frame gap",ylabel="Recording-macro pose AUC@5°",ylim=(0,1))
    ax.legend(fontsize=7)
    rates = native.groupby(["sequence","gap"]).valid.mean().groupby("gap").mean()
    fail.plot(rates.index.to_numpy(),rates.to_numpy(),marker="o",color="black")
    fail.set(xlabel="Frame gap",ylabel="Native five-point valid fraction",ylim=(0,1.02))
    for axis in (ax,fail):
        axis.set_xscale("log")
        axis.set_xticks([1,2,5,10,20],["1","2","5","10","20"])
    fig.savefig(out/"gap.png",dpi=170)
    print(primary.pivot(index="gap",columns="method",values="auc").round(3).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequences",nargs="+",type=int,required=True)
    p.add_argument("--root",type=Path,default=Path("outputs/rsvi-native-gap-solvers"))
    p.add_argument("--output",type=Path,required=True)
    report(p.parse_args())
