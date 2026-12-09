"""Check baseline replays and score temporal-prior fits at the original reference times."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from penn_camera import Camera, GAPS, SEQUENCES, SENSORS
from penn_report import relative_labels, score_pose
from rsvi_pose_report import auc
from rsvi_solve import CENTER_NS, TumRS, _load_mocap, truth_at


def read(p):
    return json.loads(p.read_text())


def collect(a):
    configs,rows=[],[]
    tum=a.dataset=="tum"
    for sensor in (("cam1",) if tum else SENSORS):
        for seq in (range(1,11) if tum else SEQUENCES):
            if tum:
                mocap=_load_mocap(f"data/tum-rsvi/dataset-seq{seq}/mav0/mocap0/data.csv")
            for gap in ((10,20) if tum else GAPS):
                folder=a.root/a.dataset/sensor/str(seq)/f"gap{gap}"
                cfg=read(folder/"config.json")
                expected={k for k,_,_ in cfg["specs"]}
                assert len(expected)==10 and int((folder/"complete").read_text())==(100 if tum else 96)
                configs.append(dict(sensor=sensor,sequence=seq,gap=gap,config=cfg))
                if tum:
                    ds=TumRS("outputs/rsvi-fit-romav2/views/cam1",sequences=[seq],strides=[gap],max_pairs=100)
                    inds=range(100)
                    base_path=Path(f"outputs/rsvi-covariance/seq{seq}/cam1/stride{gap}")
                    shifts=[0.]
                else:
                    select=cfg["parent"]["visual"]["rates"]["selection"]
                    labels=relative_labels(Camera(sensor),seq,select["times"])
                    inds=select["anchors"]
                    shifts=list(labels)
                for i in inds:
                    v=read(folder/f"{i:06d}.json")
                    assert v["source"]==i and v["shuffled_ids"]!=v["ids"]
                    assert len(v["rows"])==len(expected) and {q["method"] for q in v["rows"]}==expected
                    if tum:
                        assert v["ids"]==cfg["parent"]["matcher"]["pairs"][i]==[ds.data[i]["id1"],ds.data[i]["id2"]]
                        gt=truth_at(v["stamps"],mocap,ds.T_cam_imu,CENTER_NS)
                        assert gt is not None
                        relative=np.eye(4)
                        relative[:3,:3],relative[:3,3]=gt[0],gt[1]*gt[2]
                        cb=read(base_path/f"{i:03d}.json")
                        assert cb["ids"]==v["ids"]
                        base={r["method"]:r for r in cb["rows"]}
                        compare={"zero_075":base["angular_cov"]["model"]}
                        central=base["central_cov"]
                    else:
                        assert v["ids"]==[i,i+gap] and v["stamps"]==[select["times"][str(j)] for j in v["ids"]]
                        st=f"{i:06d}_{gap:02d}.json"
                        base={r["method"]:r for r in read(Path("outputs/penn-precision-solvers")/sensor/seq/st)["rows"]}
                        visual={r["name"]:r for r in read(Path("outputs/penn-visual-readout/test")/sensor/seq/st)["rows"]}
                        inertial={r["name"]:r for r in read(Path("outputs/penn-gyro-readout-v2/test")/sensor/seq/st)["rows"]}
                        compare={"zero_075":base["angular_cov"]["model"],"gyro_fixed":inertial["calibrated_row"]["model"],
                                 "neighbor_fixed":visual["neighbor"]["model"]}
                        central=base["central_cov"]
                    candidates=v["rows"]+[dict(method="central_cov",model=central["model"],ms=central.get("ms",central.get("fit_ms")))]
                    for shift in shifts:
                        pose=relative if tum else np.linalg.solve(labels[shift][i+gap],labels[shift][i])
                        for r in candidates:
                            b,rot,axis=score_pose(r["model"],pose)
                            angle=max(rot,axis) if b>0 else np.nan
                            delta=None
                            if r["method"] in compare:
                                other=compare[r["method"]]
                                assert (other is None)==(r["model"] is None)
                                _,rr,tt=score_pose(other,pose)
                                delta=max(abs(rot-rr),abs(axis-tt) if b>0 else 0.)
                            rows.append(dict(sensor=sensor,sequence=seq,gap=gap,source=i,source_stamp=v["stamps"][0],
                                target_stamp=v["stamps"][1],shift=shift,method=r["method"],model=json.dumps(r["model"]),
                                valid=r["model"] is not None,baseline_m=b,angle=angle,rotation=rot,translation_axis=axis,
                                replay_delta_deg=delta,fit_ms=r["ms"],neighbor_ms=v["neighbor_ms"],
                                missing_endpoints=sum(not q for q in v["neighbor_valid"])))
    return pd.DataFrame(rows),configs


def report(a):
    d,cfg=collect(a)
    dups=["sensor","sequence","source","gap","method","shift"]
    assert not d.duplicated(dups).any()
    tum=a.dataset=="tum"
    assert len(d)==(2000 if tum else 2304*3)*11
    out=Path("results")/("rs_temporal_prior_"+a.dataset)
    out.mkdir(exist_ok=True,parents=True)
    (out/"configs.json").write_text(json.dumps(cfg,indent=2)+"\n")
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    replay=d.dropna(subset=["replay_delta_deg"]).groupby(["sensor","method"]).replay_delta_deg.agg(["size","median","max"])
    replay.to_csv(out/"replays.csv")
    s=[]
    keys=["sensor","sequence","gap","method","shift"]
    for key,g in d.groupby(keys):
        assert len(g)==(100 if tum else 96)
        z=g[g.baseline_m>0]
        s.append(dict(zip(keys,key,strict=True),selected=len(g),scored=len(z),failures=int((~z.valid).sum()),
                      **{f"auc{k}":auc(z.angle,k) if len(z) else np.nan for k in (5,10,20)}))
    s=pd.DataFrame(s)
    s.to_csv(out/"recording_stride.csv",index=False)
    test=s[s.sequence.ge(3)] if tum else s[s.sequence.isin(("bs","bf"))]
    summary=test.groupby(["sensor","gap","method","shift"])[["auc5","auc10","auc20"]].mean()
    summary.to_csv(out/"confirmation.csv")
    if tum:
        test=test.copy()
        test['gap']="10+20"
        test=test.groupby(keys)[["auc5","auc10","auc20"]].mean().reset_index()
    contrasts=[]
    for (sensor,gap,shift),g in test.groupby(["sensor","gap","shift"]):
        for k in (5,10,20):
            w=g.pivot(index="sequence",columns="method",values=f"auc{k}")
            for src in ("neighbor","gyro"):
                for name in (src+"_010",src+"_075"):
                    for ref in ("zero_010","zero_075",src+"_fixed",src+"_shuffled_010","central_cov"):
                        delta=(w[name]-w[ref]).to_numpy()
                        ix=np.random.default_rng(248).integers(len(w),size=(5000,len(w)))
                        lo,hi=np.quantile(delta[ix].mean(1),[.025,.975]) if tum else [delta.min(),delta.max()]
                        contrasts.append(dict(sensor=sensor,gap=gap,shift=shift,threshold=k,method=name,baseline=ref,
                            gain=delta.mean(),lo=lo,hi=hi,interval="recording bootstrap" if tum else "traversal range",wins=int((delta>0).sum())))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    nominal=d[d["shift"].eq(0)].copy()
    nominal["motion_plus_fit_ms"]=nominal.fit_ms+np.where(nominal.method.str.startswith("neighbor"),nominal.neighbor_ms,0)
    nominal.groupby(["sensor","method"])[["fit_ms","motion_plus_fit_ms"]].median().to_csv(out/"stage_ms.csv")
    focus=test[test["shift"].eq(0)]
    if not tum:focus=focus[focus.gap.eq(15)]
    fig,axes=plt.subplots(1,focus.sensor.nunique(),figsize=(8,4),squeeze=False,layout="constrained")
    keep=["central_cov","zero_075","zero_010","neighbor_fixed","neighbor_010","gyro_fixed","gyro_010"]
    for ax,(sensor,g) in zip(axes.ravel(),focus.groupby("sensor"),strict=True):
        w=g.pivot(index="sequence",columns="method",values="auc5")
        (100*w[keep]).plot(ax=ax,marker="o",ms=3)
        ax.set(xlabel="Recording" if tum else "Traversal",ylabel="Pose AUC@5° (%)",title=sensor)
        ax.legend(fontsize=7)
    fig.savefig(out/"priors.png",dpi=160)
    print(focus.groupby(["sensor","method"]).auc5.mean().unstack().round(4).to_string())
    print(replay.to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=("tum","penn"))
    p.add_argument("--root",type=Path,default=Path("outputs/rs-temporal-prior"))
    report(p.parse_args())
