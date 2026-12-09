"""Verify image-only A calibration and compute pose transfer against the published trajectories."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from penn_camera import Camera,GAPS,OFFSETS,SEQUENCES,SENSORS
from penn_report import relative_labels,score_pose
from rsvi_pose_report import auc

NEW=("central","fixed_16ms","calibrated_row","calibrated_axis","reversed","shuffled")
BASES=("7ac_affine_lm","central_cov","angular_cov")
INDEX=["sensor","sequence","source","target","shift"]


def report(args):
    r=args.root
    parent=pd.read_csv(args.baseline/"pairs.csv.gz",float_precision="round_trip")
    assert set(parent["shift"].unique())==set(OFFSETS)
    base=parent[parent.method.isin(BASES)].set_index(INDEX+["method"]).sort_index()
    assert len(base)==2304*3*3 and base.index.is_unique
    rows=[];configs={};audits=[];curves=[];clock=[]
    for sensor in SENSORS:
        sel=json.loads((r/"calibrate"/sensor/"selection.json").read_text())
        configs[sensor]={"selection":sel}
        for seq in ("as","af"):
            cell=r/"calibrate"/sensor/seq
            assert int((cell/"complete").read_text())==96
            cfg=json.loads((cell/"config.json").read_text())
            configs[sensor]["calibrate_"+seq]=cfg
            for i in cfg["parent"]["parent"]["selection"]["anchors"]:
                v=json.loads((cell/f"{i:06d}_15.json").read_text())
                assert v["frames"]==[i,i+15] and len(v["rows"])==13
                for c in v["rows"]:
                    curves.append(dict(sensor=sensor,sequence=seq,source=i,imu_covered=v["imu_covered"],valid=v["valid"],
                                       tile0=v["tile_support"][0],tile1=v["tile_support"][1],**c))
            audit=json.loads((cell/"gyro_audit.json").read_text())
            for j,(a,z) in enumerate(zip(audit["relative_rotation_error_deg"],audit["zero_motion_error_deg"],strict=True)):
                audits.append(dict(sensor=sensor,sequence=seq,pair=j,rotation_error=a,zero_motion_error=z,
                                   gyro_gap_max_s=audit["max_imu_gap"],gyro_gap_median_s=audit["median_imu_gap"]))
        for seq in SEQUENCES:
            cell=r/"test"/sensor/seq
            assert int((cell/"complete").read_text())==288
            cfg=json.loads((cell/"config.json").read_text())
            configs[sensor]["test_"+seq]=cfg
            selected=cfg["parent"]["parent"]["selection"]
            poses=relative_labels(Camera(sensor),seq,selected["times"])
            for i in selected["anchors"]:
                for gap in GAPS:
                    v=json.loads((cell/f"{i:06d}_{gap:02d}.json").read_text())
                    indices=[i,i+gap]
                    assert v["frames"]==indices and v["stamps"]==[selected["times"][str(j)] for j in indices]
                    assert len(v["rows"])==len(NEW) and {o["name"] for o in v["rows"]}==set(NEW)
                    for shift in OFFSETS:
                        key=(sensor,seq,*indices,shift)
                        pose=np.linalg.solve(poses[shift][i+gap],poses[shift][i])
                        for o in v["rows"]:
                            b,rot,t=score_pose(o["model"],pose)
                            if o["name"]=="central":
                                ref=base.loc[(*key,"central_cov")]
                                assert v["valid"]==ref.valid
                                clock.append(dict(zip(INDEX,key,strict=True),rot_delta=rot-ref.rotation,
                                                  axis_delta=(t-ref.translation_axis) if b>0 else None))
                            rows.append(dict(zip(INDEX,key,strict=True),gap=gap,method="gyro_"+o["name"],
                                        valid=v["valid"],imu_covered=v["imu_covered"],model=json.dumps(o["model"]),
                                        axis=o["axis"],duration_s=o["units"]/120,baseline_m=b,rotation=rot,translation_axis=t,
                                        angle=max(rot,t) if b>0 else np.nan,fit_ms=o["ms"]))
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    curves=pd.DataFrame(curves)
    for (sensor,seq,name),g in curves.groupby(["sensor","sequence","name"]):
        saved=configs[sensor]["selection"]["curves"][seq][name]
        assert g.loss.count()==saved["n"]
        np.testing.assert_allclose(g.loss.mean(),saved["mean"],atol=1e-13,rtol=0)
    curves.to_csv(out/"calibration.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(audits).to_csv(out/"gyro_audit.csv",index=False)
    (out/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    replay=pd.DataFrame(clock)
    replay.to_csv(out/"central_replay.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    d=pd.DataFrame(rows)
    assert len(d)==2304*3*len(NEW) and not d.duplicated(INDEX+["method"]).any()
    d=pd.concat([d,base.reset_index()[[k for k in d if k in base.reset_index()]]],ignore_index=True)
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    cells=[]
    for (sensor,seq,gap,shift,method),g in d.groupby(["sensor","sequence","gap","shift","method"]):
        assert len(g)==96
        for band,sub in (("all",g[g.baseline_m>0]),("10cm",g[g.baseline_m>=.1])):
            cells.append(dict(sensor=sensor,sequence=seq,gap=gap,shift=shift,method=method,band=band,
                          selected=96,scored=len(sub),failures=int((~sub.valid).sum()),
                          imu_fallback=int(sub.imu_covered.eq(False).sum()) if method.startswith("gyro_") else None,
                          **{f"auc{k}":auc(sub.angle,k) if len(sub) else np.nan for k in (5,10,20)}))
    s=pd.DataFrame(cells)
    s.to_csv(out/"recordings.csv",index=False)
    test=s[s.sequence.isin(["bs","bf"])]
    diff=[]
    for (sensor,gap,shift,band),g in test.groupby(["sensor","gap","shift","band"]):
        for metric in ("auc5","auc10","auc20"):
            w=g.pivot(index="sequence",columns="method",values=metric)
            for m in ("gyro_calibrated_row","gyro_calibrated_axis","gyro_fixed_16ms"):
                for ref in ("central_cov","angular_cov","7ac_affine_lm","gyro_shuffled","gyro_reversed"):
                    delta=w[m]-w[ref]
                    diff.append(dict(sensor=sensor,gap=gap,shift=shift,band=band,metric=metric,method=m,baseline=ref,
                                     slow=delta["bs"],fast=delta["bf"],mean=delta.mean()))
    pd.DataFrame(diff).to_csv(out/"contrasts.csv",index=False)
    d.query("shift==0").groupby(["sensor","method"]).fit_ms.median().to_csv(out/"fit_ms.csv")
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for col,sensor in enumerate(SENSORS):
        g=curves[curves.sensor==sensor].groupby(["axis","units"]).loss.mean().reset_index()
        zero=g[g.units==0].loss.item()
        for axis in ("row","column"):
            z=g[g.axis==axis]
            axis0=pd.DataFrame([dict(units=0,loss=zero)]) if axis=="column" else pd.DataFrame()
            z=pd.concat([z,axis0],ignore_index=True).sort_values("units")
            axes[0,col].plot(z.units*1000/120,z.loss-zero,marker="o",ms=3,label=axis)
        axes[0,col].set(title=sensor,xlabel="Signed readout (ms)",ylabel="A traversal loss minus zero readout")
        axes[0,col].legend()
        w=test.query("sensor==@sensor and gap==15 and shift==0 and band=='all'").pivot(index="method",columns="sequence",values="auc5")
        keep=["central_cov","angular_cov","gyro_calibrated_axis","gyro_reversed"]
        (100*w.loc[keep]).plot.barh(ax=axes[1,col],color=["#247c79","#bd7446"])
        axes[1,col].set(xlabel="B traversal pose AUC@5° (%)",ylabel="")
    fig.savefig(out/"calibration.png",dpi=165)
    print(test.query("gap==15 and shift==0 and band=='all'").pivot(index=["sensor","sequence"],columns="method",values="auc5").round(4).to_string())
    print("Central replay worst absolute angle change",replay[["rot_delta","axis_delta"]].abs().max().to_dict())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs/penn-gyro-readout-v2"))
    p.add_argument("--baseline",type=Path,default=Path("results/penncosyvio_precision"))
    p.add_argument("--output",type=Path,default=Path("results/penncosyvio_gyro"))
    report(p.parse_args())
