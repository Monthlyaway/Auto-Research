"""Summarize the fixed Aria RGB and global-shutter controls by participant and gap."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc

METHODS = {"native","far","magsac","central","sensor_rows","sensor_columns","shuffle_rows"}
WEIGHTED = {"7ac_example","7ac_affine_lm","central_cov","angular_cov","angular_010","angular_columns",
            "angular_shuffled_times","angular_identity","angular_trace","angular_shuffled_cov","7ac_central_cov","7ac_angular_cov"}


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
        if a.precision:
            aux=a.precision/rec["sequence"]
            assert int((aux/"complete").read_text())==96
            extra=json.loads((aux/"config.json").read_text())
            assert extra["baseline"]==cfg and extra["matcher"]==cfg["matcher"]
            configs[rec["sequence"]]=extra
        for stream in cfg["matcher"]["streams"]:
            for i in cfg["matcher"]["anchors"]:
                for gap in cfg["matcher"]["gaps"]:
                    obj = json.loads((folder/f"{stream}_{i:03d}_{gap:02d}.json").read_text())
                    rows = obj.pop("rows")
                    assert (obj["frames"],obj["stream"],obj["clip"],obj["participant"]) == ([i,i+gap],stream,rec["clip"],rec["participant"])
                    assert {r["method"] for r in rows} == METHODS and len(rows) == len(METHODS)
                    assert obj["stamps"][0] < obj["stamps"][1]
                    if a.precision:
                        v=json.loads((aux/f"{stream}_{i:03d}_{gap:02d}.json").read_text())
                        assert all(v[k]==obj[k] for k in ("frames","stamps","stream","participant","clip","sequence","baseline_m"))
                        assert {r["method"] for r in v["rows"]}==WEIGHTED and len(v["rows"])==len(WEIGHTED)
                        for r in v["rows"]:
                            rows.append(dict(r,match_ms=v["match_ms"],aux_ms=v["aux_ms"]))
                    for row in rows:
                        r = dict(row, model=json.dumps(row["model"]))
                        pairs.append(dict(obj | r, gap=gap, source_frame=i, target_frame=i+gap,
                            angle=max(r["rotation"],r["translation_axis"]) if obj["baseline_m"]>0 else np.nan))
    d = pd.DataFrame(pairs)
    assert len(d) == 54*96*(len(METHODS)+len(WEIGHTED)*bool(a.precision))
    assert not d.duplicated(["sequence","stream","source_frame","target_frame","method"]).any()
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
            candidates=("angular_cov","angular_010","7ac_angular_cov","central_cov") if a.precision else ("sensor_rows","sensor_columns","central")
            bases=("7ac_affine_lm","central_cov","7ac_central_cov","angular_identity","angular_trace",
                   "angular_shuffled_cov","angular_shuffled_times","angular_columns","angular_cov","central") if a.precision else ("native","magsac","central","shuffle_rows","sensor_columns")
            for name in candidates:
                for base in bases:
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
        curves=("7ac_affine_lm","central_cov","angular_cov","angular_010","angular_columns") if a.precision else ("native","central","sensor_rows","sensor_columns","shuffle_rows")
        for name in curves:
            ax.plot(w.index,100*w[name],marker="o",label=name.replace("_"," "))
        ax.set(title=label,xlabel="Frame gap",xticks=w.index)
    axes[0].set_ylabel("Participant-macro pose AUC@5° (%)")
    axes[-1].legend(fontsize=8)
    fig.savefig(out/"sensor.png",dpi=165)
    if a.precision:
        d["aux_ms"]=d.aux_ms.fillna(0.)
        d["stage_sum_ms"]=d.match_ms+d.aux_ms+d.initial_ms+d.fit_ms
        d.groupby(["stream","method"])[["match_ms","aux_ms","initial_ms","fit_ms","stage_sum_ms"]].median().to_csv(out/"stage_ms.csv")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs/hot3d-solvers"))
    p.add_argument("--selection",type=Path,default=Path("results/hot3d_selection/clips.json"))
    p.add_argument("--output",type=Path,default=Path("results/hot3d_transfer"))
    p.add_argument("--precision",type=Path)
    report(p.parse_args())
