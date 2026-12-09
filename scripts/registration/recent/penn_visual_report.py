"""Audit visual rate calibration and its pose effects on the existing Penn splits."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from penn_camera import Camera, GAPS, OFFSETS, SEQUENCES, SENSORS
from penn_report import relative_labels, score_pose
from rsvi_pose_report import auc

IDS=["sensor","sequence","source","gap","shift"]
VISUAL={"central","neighbor","neighbor_reverse","neighbor_shuffle","neighbor_gyro_duration","two_frame","two_frame_reverse","two_frame_shuffle"}
PARENTS={"central_cov","angular_cov","7ac_affine_lm","gyro_calibrated_row","gyro_central"}


def report(a):
    ref=pd.read_csv(a.gyro/"pairs.csv.gz",usecols=IDS+["method","rotation","translation_axis","valid","baseline_m","angle","fit_ms"],
                    float_precision="round_trip")
    ref=ref[ref.method.isin(PARENTS)]
    assert len(ref)==2304*3*len(PARENTS)
    rows=[];curves=[];configs={};endpoints={};deltas=[]
    lookup=ref[ref.method.eq("gyro_central")].set_index(IDS)
    assert lookup.index.is_unique
    for sensor in SENSORS:
        cam=Camera(sensor)
        selected=json.loads((a.root/"calibrate"/sensor/"selection.json").read_text())
        configs[sensor]={"selection":selected}
        for seq in SEQUENCES:
            cell=a.root/"test"/sensor/seq
            assert int((cell/"complete").read_text())==288
            cfg=json.loads((cell/"config.json").read_text())
            configs[sensor][seq]=cfg
            sel=cfg["rates"]["selection"]
            assert sel==cfg["precision"]["parent"]["selection"]
            truth=relative_labels(cam,seq,sel["times"])
            if seq[0]=="a":
                cal=a.root/"calibrate"/sensor/seq
                assert int((cal/"complete").read_text())==96
                for i in sel["anchors"]:
                    v=json.loads((cal/f"{i:06d}_15.json").read_text())
                    assert v["pair"]==[i,i+15] and len(v["rows"])==14
                    for r in v["rows"]:
                        curves.append(dict(sensor=sensor,sequence=seq,frame=i,rate_source=r["source"],units=r["units"],loss=r["loss"]))
            for i in sel["anchors"]:
                for gap in GAPS:
                    name=f"{i:06d}_{gap:02d}.json"
                    v=json.loads((cell/name).read_text())
                    imu=json.loads((a.gyro_root/"test"/sensor/seq/name).read_text())
                    frames=[i,i+gap]
                    assert v["pair"]==imu["frames"]==frames and v["stamps"]==imu["stamps"]==[sel["times"][str(j)] for j in frames]
                    assert imu["imu_covered"] and v["valid"]==imu["valid"]
                    assert len(v["rows"])==len(VISUAL) and {r["name"] for r in v["rows"]}==VISUAL
                    for side,j in enumerate(frames):
                        w=np.array(v["neighbor_rates"][side]);omega=np.array(imu["rates"][side])
                        key=(sensor,seq,j)
                        e=dict(sensor=sensor,sequence=seq,frame=j,available=v["neighbor_valid"][side],stamp=v["stamps"][side],
                            error_rad_s=float(np.linalg.norm(w-omega)),zero_error_rad_s=float(np.linalg.norm(omega)),
                            neighbor_rate=float(np.linalg.norm(w)),**v["times_ms"][side])
                        if key in endpoints:assert endpoints[key]==e
                        endpoints[key]=e
                    for shift,poses in truth.items():
                        key=(sensor,seq,i,gap,shift)
                        pose=np.linalg.solve(poses[i+gap],poses[i])
                        for r in v["rows"]:
                            b,rot,t=score_pose(r["model"],pose)
                            if r["name"]=="central":
                                parent=lookup.loc[key]
                                assert parent.valid==v["valid"]
                                deltas.append((abs(rot-parent.rotation),abs(t-parent.translation_axis) if b>0 else np.nan))
                            temporal=r["name"].startswith("neighbor")
                            rows.append(dict(zip(IDS,key,strict=True),method="visual_"+r["name"],valid=v["valid"],baseline_m=b,
                                model=json.dumps(r["model"]),units=r["units"],rotation=rot,translation_axis=t,
                                angle=max(rot,t) if b>0 else np.nan,fit_ms=r["fit_ms"],extra_frames=len(v["input_frames"])-2 if temporal else 0,
                                motion_ms=sum(x["remap_ms"]+x["rate_ms"] for x in v["times_ms"]) if temporal else 0.,
                                missing_endpoints=sum(not w for w in v["neighbor_valid"]) if temporal else 0))
    replay=np.nanmax(deltas,axis=0)
    assert max(replay)<1e-5,replay
    configs["max_zero_replay_delta_deg"]=replay.tolist()
    cal=pd.DataFrame(curves)
    for (sensor,seq,src,u),g in cal.groupby(["sensor","sequence","rate_source","units"]):
        entry=configs[sensor]["selection"]["curves"][seq][src][str(u)]
        assert g.loss.count()==entry["n"]
        np.testing.assert_allclose(g.loss.mean(),entry["mean"],atol=1e-13,rtol=0)
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    (out/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    pd.DataFrame(endpoints.values()).to_csv(out/"rates.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    cal.to_csv(out/"calibration.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    d=pd.concat([pd.DataFrame(rows),ref],ignore_index=True)
    assert len(d)==2304*3*(len(VISUAL)+len(PARENTS)) and not d.duplicated(IDS+["method"]).any()
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    scores=[]
    group=["sensor","sequence","gap","shift","method"]
    for key,g in d.groupby(group):
        assert len(g)==96
        for band,s in (("all",g[g.baseline_m>0]),("10cm",g[g.baseline_m>=.1])):
            scores.append(dict(zip(group,key,strict=True),band=band,selected=96,scored=len(s),failures=int((~s.valid).sum()),
                **{f"auc{k}":auc(s.angle,k) if len(s) else np.nan for k in (5,10,20)}))
    s=pd.DataFrame(scores)
    s.to_csv(out/"recordings.csv",index=False)
    b=s[s.sequence.isin(("bs","bf"))]
    b.groupby(["sensor","gap","shift","method","band"])[["auc5","auc10","auc20"]].mean().to_csv(out/"confirmation.csv")
    nominal=d[d["shift"].eq(0)].copy()
    nominal["motion_plus_fit_ms"]=nominal.motion_ms+nominal.fit_ms
    nominal.groupby(["sensor","method"])[["motion_ms","fit_ms","motion_plus_fit_ms"]].median().to_csv(out/"stage_ms.csv")
    fig,axes=plt.subplots(1,2,figsize=(9.7,4.4),sharex=True,layout="constrained")
    show=["central_cov","angular_cov","visual_two_frame","visual_neighbor","visual_neighbor_gyro_duration","gyro_calibrated_row"]
    for sensor,ax in zip(SENSORS,axes,strict=True):
        t=b.query("gap==15 and shift==0 and band=='all' and sensor==@sensor")
        w=t.pivot(index="method",columns="sequence",values="auc5")
        (100*w.loc[show]).plot.barh(ax=ax,color=["#c17d49","#398589"])
        ax.set(xlabel="Pose AUC@5° (%)",ylabel="",title=sensor)
    fig.savefig(out/"sources.png",dpi=165)
    print(b.query("gap==15 and shift==0 and band=='all'").pivot(index=["sensor","sequence"],columns="method",values="auc5").round(4).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs/penn-visual-readout"))
    p.add_argument("--gyro-root",type=Path,default=Path("outputs/penn-gyro-readout-v2"))
    p.add_argument("--gyro",type=Path,default=Path("results/penncosyvio_gyro"))
    p.add_argument("--output",type=Path,default=Path("results/penncosyvio_visual"))
    report(p.parse_args())
