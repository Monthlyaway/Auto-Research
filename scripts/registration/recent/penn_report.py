"""Aggregate frozen cross-hardware results by the original slow/fast traversal split."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from penn_camera import Camera,GAPS,OFFSETS,SEQUENCES,SENSORS,camera_poses
from rsvi_pose_report import auc

METHODS={"native","far","magsac","central","sensor_rows","sensor_columns","shuffle_rows"}


EXTRA={"7ac_example","7ac_affine_lm","7ac_physical_lm","central_cov","angular_identity",
       "angular_trace","angular_shuffle","angular_cov","7ac_angular_cov","7ac_central_cov"}


def relative_labels(camera, seq, times):
    ids=sorted(map(int,times))
    stamps=np.array([times[str(i)] for i in ids])
    return {shift:dict(zip(ids,camera_poses(seq,stamps+shift,camera),strict=True)) for shift in OFFSETS}


def score_pose(model,pose):
    baseline=float(np.linalg.norm(pose[:3,3]))
    if model is None:
        return baseline,180.,180. if baseline>0 else None
    m=np.asarray(model)
    cos=(np.trace(pose[:3,:3].T@m[:3])-1)*.5
    rotation=float(np.rad2deg(np.arccos(np.clip(cos,-1.,1.))))
    axis=None
    if baseline>0:
        dot=np.dot(pose[:3,3]/baseline,m[3]/np.linalg.norm(m[3]))
        axis=float(np.rad2deg(np.arccos(np.clip(abs(dot),0.,1.))))
    return baseline,rotation,axis


def extend(obj,aux_path,labels):
    extra=json.loads(aux_path.read_text())
    for k in ("frames","stamps","stream"):
        assert obj[k]==extra[k]
    assert len(extra["rows"])==len(EXTRA) and {r["method"] for r in extra["rows"]}==EXTRA
    i,j=obj["frames"]
    parent={r["method"]:r for r in obj["rows"]}
    for shift,poses in labels.items():
        relative=np.linalg.solve(poses[j],poses[i])
        for item in tuple(obj["scores"]):
            if item["shift"]!=shift or item["method"] not in parent:
                continue
            ref=score_pose(parent[item["method"]]["model"],relative)
            for v,k in zip(ref,("baseline_m","rotation","translation_axis"),strict=True):
                if v is None:
                    assert item[k] is None
                else:
                    np.testing.assert_allclose(v,item[k],atol=2e-4,rtol=0)
        for row in extra["rows"]:
            base,r,t=score_pose(row["model"],relative)
            obj["scores"].append(dict(method=row["method"],shift=shift,baseline_m=base,rotation=r,translation_axis=t))
    for row in extra["rows"]:
        row.update(match_ms=extra["match_ms"],aux_ms=extra["aux_ms"])
    obj["rows"].extend(extra["rows"])


def report(a):
    rows=[];configs={};audits=[];clocks=[]
    methods=METHODS|EXTRA if a.precision else METHODS
    for sensor in SENSORS:
        for seq in SEQUENCES:
            tag=f"{sensor}/{seq}"
            cell=a.root/tag
            frames=a.frames/tag
            cfg=json.loads((cell/"config.json").read_text())
            selected=cfg["matcher"]["selection"]
            assert (selected["sensor"],selected["sequence"])==(sensor,seq)
            assert int((cell/"complete").read_text())==288 and len(selected["anchors"])==96
            configs[tag]=cfg
            if a.precision:
                extra=a.precision/tag
                assert int((extra/"complete").read_text())==288
                extra_cfg=json.loads((extra/"config.json").read_text())
                assert extra_cfg["baseline"]==cfg
                configs[tag]=extra_cfg
                labels=relative_labels(Camera(sensor),seq,selected["times"])
            clocks.append(dict(sensor=sensor,sequence=seq,**json.loads((frames/"clock.json").read_text())))
            if seq in ("as","af"):
                audits.append(pd.read_csv(frames/"tag_audit.csv").assign(sensor=sensor,sequence=seq))
            for i in selected["anchors"]:
                for gap in GAPS:
                    obj=json.loads((cell/f"{i:06d}_{gap:02d}.json").read_text())
                    assert obj["frames"]==[i,i+gap] and obj["stream"]==sensor
                    assert obj["stamps"]==[selected["times"][str(j)] for j in obj["frames"]]
                    if a.precision:
                        extend(obj,extra/f"{i:06d}_{gap:02d}.json",labels)
                    preds={r["method"]:r for r in obj["rows"]}
                    assert len(obj["rows"])==len(methods) and set(preds)==methods
                    assert len(obj["scores"])==len(OFFSETS)*len(methods)
                    assert {(s["method"],s["shift"]) for s in obj["scores"]}=={(m,s) for m in methods for s in OFFSETS}
                    for r in obj["scores"]:
                        pred=preds[r["method"]]
                        rows.append(dict(sensor=sensor,sequence=seq,split="confirmation" if seq[0]=="b" else "development",
                            source=i,target=i+gap,gap=gap,source_time=obj["stamps"][0],target_time=obj["stamps"][1],**r,
                            valid=pred["valid"],model=json.dumps(pred["model"]),gpu=cfg["matcher"]["gpu"],match_ms=pred.get("match_ms",obj["match_ms"]),aux_ms=pred.get("aux_ms",0.),
                            initial_ms=pred["initial_ms"],fit_ms=pred["fit_ms"],angle=max(r["rotation"],r["translation_axis"])
                            if r["baseline_m"]>0 else np.nan))
    d=pd.DataFrame(rows)
    assert len(d)==2304*3*len(methods) and not d.duplicated(["sensor","sequence","source","target","method","shift"]).any()
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    pd.DataFrame(clocks).to_csv(out/"clock.csv",index=False)
    pd.concat(audits,ignore_index=True).to_csv(out/"development_tags.csv",index=False)
    names=["sensor","split","sequence","gap","shift","method"]
    cells=[]
    for keys,group in d.groupby(names):
        assert len(group)==96
        for support,subset in (("all",group[group.baseline_m>0]),("10cm",group[group.baseline_m>=.1])):
            cells.append(dict(zip(names,keys,strict=True),support=support,selected=96,scored=len(subset),
                              failures=int((~subset.valid).sum()),median_motion_m=subset.baseline_m.median(),
                              median_rotation=subset.rotation.median(),median_axis=subset.translation_axis.median(),
                              **{f"auc{k}":auc(subset.angle,k) if len(subset) else np.nan for k in (5,10,20)}))
    scores=pd.DataFrame(cells)
    scores.to_csv(out/"recordings.csv",index=False)
    metrics=["auc5","auc10","auc20"]
    summary=scores.groupby(["sensor","split","gap","shift","support","method"])[metrics].mean()
    summary.to_csv(out/"summary.csv")
    contrasts=[]
    for key,g in scores.groupby(["sensor","split","gap","shift","support"]):
        for k in metrics:
            w=g.pivot(index="sequence",columns="method",values=k)
            for name in (("angular_cov","7ac_angular_cov") if a.precision else ("sensor_rows","sensor_columns")):
                for ref in (("central_cov","7ac_central_cov","angular_identity","angular_shuffle","angular_trace","7ac_affine_lm","7ac_physical_lm","sensor_rows","native","magsac")
                            if a.precision else ("central","native","shuffle_rows","magsac")):
                    delta=w[name]-w[ref]
                    contrasts.append(dict(zip(["sensor","split","gap","shift","support"],key,strict=True),metric=k,
                        method=name,baseline=ref,gain=delta.mean(),slow=delta.loc["bs" if key[1]=="confirmation" else "as"],
                        fast=delta.loc["bf" if key[1]=="confirmation" else "af"]))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    nominal=d[d["shift"]==0].copy()
    nominal["sum_ms"]=nominal.match_ms+nominal.aux_ms+nominal.initial_ms+nominal.fit_ms
    nominal.groupby(["sensor","gpu","method"])[["match_ms","aux_ms","initial_ms","fit_ms","sum_ms"]].median().to_csv(out/"stage_ms.csv")
    test=scores.query("split=='confirmation' and support=='all' and shift==0")
    fig,axes=plt.subplots(1,2,figsize=(9.2,3.8),layout="constrained",sharey=True)
    for ax,sensor in zip(axes,SENSORS,strict=True):
        for m in (("7ac_affine_lm","central_cov","angular_cov") if a.precision else ("central","sensor_rows","shuffle_rows")):
            for seq,style in (("bs","-"),("bf","--")):
                g=test[(test.sensor==sensor)&(test.method==m)&(test.sequence==seq)]
                color={"7ac_affine_lm":"#ac7047","central_cov":"#555555","angular_cov":"#197674","central":"#555555","sensor_rows":"#197674","shuffle_rows":"#ac7047"}[m]
                ax.plot(g.gap,100*g.auc5,ls=style,color=color,marker="o",ms=3,label=f"{seq.upper()} {m.replace('_',' ')}")
        ax.set(title="Tango Bottom RGB" if sensor=="tango_bottom" else "GoPro C2",xlabel="Frame gap",xticks=GAPS)
    axes[0].set_ylabel("Pose AUC@5° (%)")
    axes[1].legend(fontsize=7)
    fig.savefig(out/"traversals.png",dpi=165)
    print(test.query("gap==15").pivot(index=["sensor","sequence"],columns="method",values="auc5").round(4))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs/penn-solvers"))
    p.add_argument("--precision",type=Path)
    p.add_argument("--frames",type=Path,default=Path("outputs/penn-frames"))
    p.add_argument("--output",type=Path,default=Path("results/penncosyvio_transfer"))
    report(p.parse_args())
