"""Summarize the fixed Aria RGB and global-shutter controls by participant and gap."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc

METHODS = {"native","far","magsac","central","sensor_rows","sensor_columns","shuffle_rows"}


def report(a):
    recordings = json.loads(a.selection.read_text())["clips"]
    assert len(recordings) == 54
    pairs, configs = [], {}
    for rec in recordings:
        folder = a.root/rec["sequence"]
        assert int((folder/"complete").read_text()) == 96
        cfg = json.loads((folder/"config.json").read_text())
        assert cfg["matcher"]["clip"] == rec
        configs[rec["sequence"]] = cfg
        for stream in cfg["matcher"]["streams"]:
            for i in cfg["matcher"]["anchors"]:
                for gap in cfg["matcher"]["gaps"]:
                    obj = json.loads((folder/f"{stream}_{i:03d}_{gap:02d}.json").read_text())
                    rows = obj.pop("rows")
                    assert (obj["frames"],obj["stream"],obj["clip"],obj["participant"]) == ([i,i+gap],stream,rec["clip"],rec["participant"])
                    assert {r["method"] for r in rows} == METHODS and len(rows) == len(METHODS)
                    assert obj["stamps"][0] < obj["stamps"][1]
                    for row in rows:
                        r = dict(row, model=json.dumps(row["model"]))
                        pairs.append(dict(obj, **r, gap=gap, source_frame=i, target_frame=i+gap,
                            angle=max(r["rotation"],r["translation_axis"]) if obj["baseline_m"]>0 else np.nan))
    d = pd.DataFrame(pairs)
    assert len(d) == 54*96*len(METHODS)
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    cells = []
    for key,rows in d.groupby(["participant","sequence","stream","gap","method"]):
        for label, g in (("all_positive",rows[rows.baseline_m>0]),("below_2cm",rows.query("0 < baseline_m < .02")),
                         ("at_least_2cm",rows[rows.baseline_m>=.02])):
            cells.append(dict(zip(["participant","sequence","stream","gap","method"],key,strict=True),support=label,
                selected=len(rows),scored=len(g),failures=int((~g.valid).sum()),baseline_m=g.baseline_m.median(),
                rotation_deg=g.rotation.median(),translation_angle_deg=g.translation_axis.median(),
                **{f"auc{k}":auc(g.angle,k) if len(g) else np.nan for k in (5,10,20)},
                rotation_auc5=auc(g.rotation,5) if len(g) else np.nan))
    s = pd.DataFrame(cells)
    s.to_csv(out/"recordings.csv",index=False)
    keys = ["support","stream","gap","method"]
    metrics = ["auc5","auc10","auc20","rotation_auc5"]
    participants = s.groupby(keys+["participant"])[metrics].mean().reset_index()
    participants.to_csv(out/"participants.csv",index=False)
    summary = participants.groupby(keys)[metrics].mean().join(s.groupby(keys)[["scored","failures"]].sum())
    summary.to_csv(out/"summary.csv")
    contrasts = []
    for (support, stream, gap),g in participants.groupby(["support","stream","gap"]):
        for metric in metrics:
            pivot = g.pivot(index="participant",columns="method",values=metric).dropna()
            if pivot.empty: continue
            indices = np.random.default_rng(248).integers(len(pivot),size=(5000,len(pivot)))
            for name in ("sensor_rows","sensor_columns","central"):
                for base in ("native","magsac","central","shuffle_rows","sensor_columns"):
                    if name == base: continue
                    delta = (pivot[name]-pivot[base]).to_numpy()
                    lo,hi = np.quantile(delta[indices].mean(1),[.025,.975])
                    contrasts.append(dict(support=support,stream=stream,gap=gap,metric=metric,method=name,base=base,
                                          gain=delta.mean(),lo=lo,hi=hi,wins=int((delta>0).sum()),participants=len(pivot)))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    chart = summary.reset_index().query("support=='all_positive'")
    fig,axes=plt.subplots(1,2,figsize=(9,4),sharey=True,layout="constrained")
    for ax,(stream,label) in zip(axes,(("214-1","Rolling RGB"),("1201-1","Global monochrome")),strict=True):
        w=chart[chart.stream==stream].pivot(index="gap",columns="method",values="auc5")
        for name in ("native","central","sensor_rows","sensor_columns","shuffle_rows"):
            ax.plot(w.index,100*w[name],marker="o",label=name.replace("_"," "))
        ax.set(title=label,xlabel="Frame gap",xticks=w.index)
    axes[0].set_ylabel("Participant-macro pose AUC@5° (%)")
    axes[-1].legend(fontsize=8)
    fig.savefig(out/"sensor.png",dpi=165)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs/hot3d-solvers"))
    p.add_argument("--selection",type=Path,default=Path("results/hot3d_selection/clips.json"))
    p.add_argument("--output",type=Path,default=Path("results/hot3d_transfer"))
    report(p.parse_args())
