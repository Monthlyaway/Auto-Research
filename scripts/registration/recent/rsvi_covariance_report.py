"""Evaluate covariance propagation with recording-level pairing and isotropic replays."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc
from rsvi_two_frame_report import IDS


def report(a):
    rows=[];configs={}
    for seq in range(3,11) if a.split=="confirm" else (1,2):
        for cam in ("cam1","cam0"):
            for gap in (10,20):
                tag=f"seq{seq}/{cam}/stride{gap}"
                cell=a.root/tag
                cfg=json.loads((cell/"config.json").read_text())
                configs[tag]=cfg
                assert int((cell/"complete").read_text())==100
                expected={v[0] for v in cfg["variants"]}
                for i,ids in enumerate(cfg["matcher"]["pairs"]):
                    obj=json.loads((cell/f"{i:03d}.json").read_text())
                    assert (obj["sequence"],obj["camera"],obj["stride"],obj["pair"],obj["ids"])==(seq,cam,gap,i,ids)
                    assert len(obj["rows"])==len(expected) and {r["method"] for r in obj["rows"]}==expected
                    stamps=[int(v.split("_")[1]) for v in ids]
                    for r in obj["rows"]:
                        rows.append(dict(zip(IDS,(seq,cam,gap,i,*stamps),strict=True),gpu=obj["gpu"],match_ms=obj["match_ms"],
                             initial_ms=obj["initial_ms"],truth_available=obj["truth_available"],condition=obj["median_condition"],
                             min_precision=obj["min_precision"],max_precision=obj["max_precision"],**dict(r,model=json.dumps(r["model"]),omega=json.dumps(r["omega"])),
                             angle=max(r["rotation"],r["translation_axis"])))
    d=pd.DataFrame(rows)
    parent=Path("results")/("rsvi_romav2_confirm" if a.split=="confirm" else "rsvi_romav2_two_frame_dev")/"pairs.csv.gz"
    p=pd.read_csv(parent)
    raw=p[p.method.isin(["pose_only","physical","false_rolling","7ac_affine_lm","7ac_example"])].copy()
    raw["method"]=raw.method.replace({"physical":"prior_angular","false_rolling":"prior_angular"})
    joint=d.query("method=='central_identity'").set_index(IDS).sort_index()
    control=raw.query("method=='pose_only'").set_index(IDS).sort_index()
    pd.testing.assert_index_equal(joint.index,control.index)
    np.testing.assert_array_equal(joint.truth_available,control.truth_available)
    assert (joint.valid==control.valid).all()
    replay=(joint.angle-control.angle).abs()
    # Same optimum, with roundoff from an explicit quadratic form and its numerical Jacobian.
    checked=replay[joint.truth_available & joint.valid]
    if checked.max()>.02:raise ValueError(("central replay degree difference",checked.nlargest(4).to_dict()))
    raw["initial_ms"]=raw["initial_solver_ms"]
    raw=raw.rename(columns={"match_gpu":"gpu"})
    fields=IDS+["method","truth_available","valid","rotation","translation_axis","angle","model","match_ms","initial_ms","ms","gpu"]
    d=pd.concat([d,raw[fields]],ignore_index=True)
    out=Path("results")/("rsvi_covariance_"+a.split)
    out.mkdir(parents=True,exist_ok=True)
    (out/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    checked.describe(percentiles=[.5,.95,.99]).to_csv(out/"central_replay_degrees.csv")
    scores=[]
    for (seq,cam,gap,name),g in d.groupby(["sequence","camera","stride","method"]):
        g=g[g.truth_available]
        scores.append(dict(sequence=seq,camera=cam,stride=gap,method=name,scored=len(g),failures=int((~g.valid).sum()),
                          median_rotation=g.rotation.median(),median_axis=g.translation_axis.median(),
                          **{f"auc{k}":auc(g.angle,k) for k in (5,10,20)}))
    s=pd.DataFrame(scores)
    s.to_csv(out/"recording_stride.csv",index=False)
    table=s.groupby(["camera","method"])[["auc5","auc10","auc20"]].mean()
    table.to_csv(out/"scores.csv")
    d.groupby(["camera","gpu","method"])[["match_ms","initial_ms","ms"]].median().to_csv(out/"cost.csv")
    contrasts=[]
    for (cam,metric),w in (( (cam,k),g.groupby(["sequence","method"])[f"auc{k}"].mean().unstack())
                            for cam,g in s.groupby("camera") for k in (5,10,20)):
        n=len(w)
        draws=np.random.default_rng(248).integers(n,size=(5000,n))
        for method in ("central_cov","angular_cov","fixed_rows_cov","angular_trace","angular_identity"):
            for ref in w:
                if method==ref:continue
                delta=(w[method]-w[ref]).to_numpy()
                lo,hi=np.quantile(delta[draws].mean(1),[.025,.975])
                contrasts.append(dict(camera=cam,threshold=metric,method=method,baseline=ref,gain=delta.mean(),
                                      lo=lo,hi=hi,wins=int((delta>0).sum()),recordings=n))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,(cam,g) in zip(axes,s.groupby("camera",sort=True),strict=True):
        w=g.groupby(["sequence","method"]).auc5.mean().unstack()
        for name in ("central_identity","central_cov","angular_identity","angular_trace","angular_cov","angular_shuffle"):
            ax.plot(w.index,100*w[name],marker="o",ms=3,label=name.replace("_"," "))
        ax.set(title="Global shutter" if cam=="cam0" else "Rolling shutter",xticks=w.index,xlabel="TUM recording",ylabel="Pose AUC@5° (%)")
    axes[1].legend(fontsize=7)
    fig.savefig(out/"precision.png",dpi=165)
    print(table.round(4).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=["dev","confirm"])
    p.add_argument("--root",type=Path,default=Path("outputs/rsvi-covariance"))
    report(p.parse_args())
