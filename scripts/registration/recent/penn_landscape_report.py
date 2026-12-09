"""Measure fixed-calibration and per-pair gyro headroom on the two Penn B traversals."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from penn_camera import Camera, GAPS, OFFSETS, SENSORS
from penn_report import relative_labels, score_pose
from rsvi_pose_report import auc

CELL = ["sensor", "sequence", "gap", "shift", "support"]
PAIR = ["sensor", "sequence", "source", "gap", "shift"]
METRICS = (5, 10, 20)


def collect(root, deployed):
    rows, configs = [], {}
    for sensor in SENSORS:
        cam = Camera(sensor)
        for seq in ("bs", "bf"):
            cell = root/sensor/seq
            cfg = json.loads((cell/"config.json").read_text())
            assert int((cell/"complete").read_text()) == 288
            assert cfg["parent"] == deployed[sensor]["test_"+seq]
            configs[sensor+"/"+seq] = cfg
            selection = cfg["parent"]["parent"]["parent"]["selection"]
            truth = relative_labels(cam, seq, selection["times"])
            expected = {(axis, u) for axis in cfg["axes"] for u in cfg["durations"] if axis=="row" or u}
            assert len(expected) == 13
            for i in selection["anchors"]:
                for gap in GAPS:
                    v = json.loads((cell/f"{i:06d}_{gap:02d}.json").read_text())
                    assert v["frames"] == [i, i+gap]
                    assert v["stamps"] == [selection["times"][str(j)] for j in v["frames"]]
                    assert len(v["rows"]) == len(expected) and {(r["axis"],r["units"]) for r in v["rows"]} == expected
                    for shift, poses in truth.items():
                        relative = np.linalg.solve(poses[i+gap],poses[i])
                        for r in v["rows"]:
                            baseline, rot, axis = score_pose(r["model"],relative)
                            rows.append(dict(sensor=sensor, sequence=seq, source=i, gap=gap, shift=shift,
                                axis=r["axis"], units=r["units"], name=f"{r['axis']}_{r['units']}",
                                valid=v["valid"], imu_covered=v["imu_covered"], baseline_m=baseline,
                                model=json.dumps(r["model"]), rotation=rot, translation_axis=axis,
                                angle=max(rot,axis) if baseline>0 else np.nan))
    d = pd.DataFrame(rows)
    assert len(d)==1152*len(OFFSETS)*13 and not d.duplicated(PAIR+["name"]).any()
    return d, configs


def score_cells(d):
    cells = []
    for support,sub in (("all",d[d.baseline_m>0]),("10cm",d[d.baseline_m>=.1])):
        for key,g in sub.groupby(CELL[:4]):
            base = dict(zip(CELL[:4],key,strict=True),support=support)
            by_pair = g.pivot(index="source",columns="name",values="angle")
            assert by_pair.shape[1]==13 and np.isfinite(by_pair).all().all()
            by_pair["pair_oracle"] = by_pair.min(axis=1)
            for name,errs in by_pair.items():
                cells.append(dict(base,name=name,scored=len(errs),**{f"auc{k}":auc(errs,k) for k in METRICS}))
    return pd.DataFrame(cells)


def report(a):
    deployed = json.loads((a.gyro/"configs.json").read_text())
    d, configs = collect(a.root,deployed)
    baseline = pd.read_csv(a.gyro/"pairs.csv.gz",float_precision="round_trip")
    baseline = baseline[baseline.method.eq("gyro_calibrated_axis") & baseline.sequence.isin(("bs","bf"))]
    selected = {s:"%s_%d"%tuple(deployed[s]["selection"]["joint"]) for s in SENSORS}
    replay = d[d.name.eq(d.sensor.map(selected))].merge(baseline,on=PAIR,suffixes=("", "_deployed"),validate="one_to_one")
    assert len(replay)==1152*3 and replay.valid.eq(replay.valid_deployed).all()
    np.testing.assert_allclose(replay.angle,replay.angle_deployed,rtol=0,atol=1e-10,equal_nan=True)
    s = score_cells(d)
    contrasts = []
    for (sensor,shift,support),g in s.groupby(["sensor","shift","support"]):
        for k in METRICS:
            metric = f"auc{k}"
            avg = g.groupby(["gap","name"])[metric].mean().unstack()
            grid = avg.drop(columns="pair_oracle")
            # One label-selected configuration across both B traversals AND all three gaps.
            best = grid.mean().idxmax()
            for gap, choices in avg.iterrows():
                local = grid.loc[gap].idxmax()
                modes = {"central":"row_0","deployed":selected[sensor],"best_fixed_B":best,
                         "best_gap_B":local,"pair_oracle":"pair_oracle"}
                for mode,name in modes.items():
                    by_seq = g[(g.gap==gap)&(g.name==name)].set_index("sequence")
                    contrasts.append(dict(sensor=sensor,shift=shift,support=support,threshold=k,gap=gap,
                        selection=mode,name=name,auc=choices[name],slow=by_seq.loc["bs",metric],
                        fast=by_seq.loc["bf",metric],scored=by_seq.scored.sum()))
    out = a.output
    out.mkdir(parents=True,exist_ok=True)
    s.to_csv(out/"recordings.csv",index=False)
    summary=pd.DataFrame(contrasts)
    summary.to_csv(out/"headroom.csv",index=False)
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    fig,axes=plt.subplots(1,2,figsize=(9.2,3.8),sharey=True,layout="constrained")
    for ax,sensor in zip(axes,SENSORS,strict=True):
        g=s[(s.sensor==sensor)&s["shift"].eq(0)&s.support.eq("all")&s.gap.eq(15)]
        zero=g[g.name=="row_0"].auc5.mean()
        for axis in ("row","column"):
            curve={int(n.split("_")[1]):v for n,v in g.groupby("name").auc5.mean().items() if n.startswith(axis+"_")}
            curve[0]=zero
            points=sorted(curve)
            ax.plot(np.asarray(points)*1000/120,[100*curve[u] for u in points],marker="o",label=axis)
        oracle=100*g[g.name=="pair_oracle"].auc5.mean()
        ax.axhline(oracle,ls=":",color="black",label="Per-pair label oracle")
        pick=selected[sensor]
        ax.scatter(int(pick.split("_")[1])*1000/120,100*g[g.name==pick].auc5.mean(),marker="*",s=130,c="black",label="A-only selection")
        ax.set(xlabel="Signed readout (ms)",title=sensor)
    axes[0].set_ylabel("B traversal pose AUC@5° (%)")
    axes[1].legend(fontsize=8)
    fig.savefig(out/"readout.png",dpi=165)
    print(summary.query("gap==15 and shift==0 and support=='all' and threshold==5").round(4).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs/penn-readout-landscape"))
    p.add_argument("--gyro",type=Path,default=Path("results/penncosyvio_gyro"))
    p.add_argument("--output",type=Path,default=Path("results/penncosyvio_landscape"))
    report(p.parse_args())
