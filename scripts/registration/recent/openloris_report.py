"""Aggregate held-out office pose and timestamp sensitivity with matched pair support."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from rsvi_pose_report import auc


def report(a):
    rows,configs=[],{}
    for seq in a.sequences:
        tag=f"office1-{seq}"
        folder=a.root/"openloris-solvers"/tag
        cfg=json.loads((folder/"config.json").read_text())
        configs[tag]=cfg
        assert int((folder/"complete").read_text())==len(cfg["selection"]["pairs"])==256
        if a.planar_readout:
            extra=a.root/"openloris-planar-readout"/tag
            extra_cfg=json.loads((extra/"config.json").read_text())
            assert int((extra/"complete").read_text())==256 and extra_cfg["parent"]==cfg
            configs[tag+"/planar_readout"]=extra_cfg
        targets=json.loads((a.root/"openloris-rs"/tag/"targets.json").read_text())
        for i,(pair,truth) in enumerate(zip(cfg["selection"]["pairs"],targets["relative"],strict=True)):
            pred=json.loads((folder/f"{i:03d}.json").read_text())
            assert pred["i"]==i and pred["pair"]==pair and len({v["method"] for v in pred["rows"]})==10
            if a.planar_readout:
                addition=json.loads((extra/f"{i:03d}.json").read_text())
                assert all(addition[k]==pred[k] for k in ("i","pair","match_ms"))
                assert {v["method"] for v in addition["rows"]}=={"planar_yaw","planar_repeated","planar_shuffle","planar_free_rates"}
                pred["rows"].extend(addition["rows"])
            common=all(p is not None and np.linalg.norm(np.asarray(p)[:3,3])>1e-8 for p in truth.values())
            for label,gt in truth.items():
                if gt is None: continue
                pose=np.asarray(gt)
                baseline=np.linalg.norm(pose[:3,3])
                if baseline<=1e-8: continue
                axis=pose[:3,3]/baseline
                for v in pred["rows"]:
                    rotation,angle=180.,180.
                    if v["valid"]:
                        m=np.asarray(v["model"])
                        rotation=np.rad2deg(Rotation.from_matrix(m[:3]@pose[:3,:3].T).magnitude())
                        angle=np.rad2deg(np.arccos(np.clip(abs(axis@m[3])/np.linalg.norm(m[3]),0,1)))
                    rows.append(dict(sequence=seq,gap=pair["gap"],pair=i,source=pair["stamps"][0],target=pair["stamps"][1],
                            reference=label,common=common,baseline_m=baseline,truth_rotation_deg=np.rad2deg(Rotation.from_matrix(pose[:3,:3]).magnitude()),
                            method=v["method"],valid=v["valid"],rotation=rotation,axis=angle,angle=max(rotation,angle),
                            gpu=cfg["matcher"]["gpu"],match_ms=pred["match_ms"],fit_ms=v["ms"],initial_ms=v["initial_ms"],
                            pipeline_ms=pred["match_ms"]+v["ms"]+v["initial_ms"],model=json.dumps(v["model"]),
                            omega=json.dumps(v.get("omega")),inliers=v.get("inliers")))
    d=pd.DataFrame(rows)
    out=a.output
    out.mkdir(exist_ok=True,parents=True)
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    scores=[]
    for (seq,gap,ref,method),g in d.groupby(["sequence","gap","reference","method"]):
        for support,mask in (("all",np.ones(len(g),bool)),("baseline_2cm",g.baseline_m>=.02),("common_times",g.common)):
            f=g[mask]
            scores.append(dict(sequence=seq,gap=gap,reference=ref,method=method,support=support,selected=64,scored=len(f),
                          failures=int((~f.valid).sum()),baseline_m=f.baseline_m.median(),truth_rotation=f.truth_rotation_deg.median(),
                          median_rotation=f.rotation.median(),median_axis=f.axis.median(),
                          **{f"auc{k}":auc(f.angle,k) if len(f) else np.nan for k in (5,10,20)},
                          rotation_auc5=auc(f.rotation,5) if len(f) else np.nan))
    s=pd.DataFrame(scores)
    s.to_csv(out/"scores.csv",index=False)
    names=["physical_500","effective500","physical_5000","upright_planar_2pt"]
    refs=["central_500","central_5000","far_5pt","magsac_5pt","shuffle_500","upright_planar_2pt","physical_5000"]
    if a.planar_readout:
        names=["planar_yaw","planar_free_rates"]
        refs=["planar_repeated","planar_shuffle","upright_planar_2pt","physical_500","effective500","magsac_5pt"]
    contrasts=[]
    for (gap,stamp,support),g in s.groupby(["gap","reference","support"]):
        for metric in ("auc5","auc10","auc20","rotation_auc5"):
            w=g.pivot(index="sequence",columns="method",values=metric).dropna()
            if w.empty: continue
            ix=np.random.default_rng(248).integers(len(w),size=(5000,len(w)))
            for name in names:
                for base in refs:
                    if base==name: continue
                    delta=(w[name]-w[base]).to_numpy()
                    ci=np.quantile(delta[ix].mean(axis=1),[.025,.975]) if len(w)>1 else (np.nan,np.nan)
                    contrasts.append(dict(gap=gap,reference=stamp,support=support,metric=metric,method=name,baseline=base,
                        score=w[name].mean(),base=w[base].mean(),gain=delta.mean(),lo=ci[0],hi=ci[1],
                        wins=int((delta>0).sum()),recordings=len(w)))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    d.query("reference=='nominal'").groupby(["gpu","gap","method"])[["match_ms","initial_ms","fit_ms","pipeline_ms"]].median().to_csv(out/"timing.csv")
    w=s.query("reference=='nominal' and support=='all'").groupby(["gap","method"]).auc5.mean().unstack()
    fig,ax=plt.subplots(figsize=(7.5,4),layout="constrained")
    display=["magsac_5pt","far_5pt","central_500","physical_500","effective500","upright_planar_2pt"]
    if a.planar_readout:
        display=["upright_planar_2pt","planar_yaw","planar_shuffle","planar_free_rates","physical_500","effective500"]
    w[display].plot(marker="o",ax=ax)
    ax.set(xlabel="D435i color frame separation",ylabel="Recording-macro pose AUC@5°",xscale="log",ylim=(0,1))
    ax.set_xticks(w.index,w.index.astype(str))
    ax.legend(fontsize=8,ncol=2)
    fig.savefig(out/"pose.png",dpi=165)
    print(w.round(3).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequences",nargs="+",type=int,required=True)
    p.add_argument("--root",type=Path,default=Path("outputs"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--planar-readout",action="store_true")
    report(p.parse_args())
