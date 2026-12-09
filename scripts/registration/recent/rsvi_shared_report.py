"""Score sharing after checking every frame identity and original weighted estimate."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc

METHODS = {"shared","repeated_prior","shuffled_association","averaged","unshared","fixed_original","measured_gyro"}
KEYS = ["sequence","stride","pair","source_ns","target_ns"]


def report(args):
    seqs = range(3,11) if args.split == "confirm" else (1,2)
    previous = pd.read_csv(Path("results")/f"rsvi_covariance_{args.split}"/"pairs.csv.gz",
                           low_memory=False, usecols=KEYS+["camera","method","valid","angle","rotation","translation_axis","omega","model"])
    previous = previous.query("camera=='cam1' and method=='angular_cov'").set_index(KEYS)
    assert len(previous)==len(seqs)*200 and previous.index.is_unique
    rows, counts, exposures, configs = [], [], [], {}
    for seq in seqs:
        cell=args.root/f"seq{seq}"
        assert int((cell/"complete").read_text())==200
        cfg=json.loads((cell/"config.json").read_text())
        configs[seq]=cfg
        counts.append(dict(sequence=seq,graph_ms=float((cell/"graph_ms.txt").read_text()),**json.loads((cell/"recording.json").read_text())))
        for gap in (10,20):
            for i in range(100):
                v=json.loads((cell/f"{gap:02d}-{i:03d}.json").read_text())
                assert (v["sequence"],v["gap"],v["pair"])==(seq,gap,i)
                assert v["ids"]==cfg["sources"][f"seq{seq}/cam1/stride{gap}"]["matcher"]["pairs"][i]
                key=(seq,gap,i,*[int(s.split("_")[1]) for s in v["ids"]])
                old=previous.loc[key]
                np.testing.assert_allclose(v["original_scores"],[old.rotation,old.translation_axis],atol=1e-8)
                assert v["valid"]==old.valid
                assert len(v["rows"])==len(METHODS) and {r["method"] for r in v["rows"]}==METHODS
                assert v["valid"] or all(r["model"] is None for r in v["rows"])
                parent=dict(method="two_image",rotation=old.rotation,translation_axis=old.translation_axis,
                            model=json.loads(old.model),omega=json.loads(old.omega) if old.valid else None,fit_ms=0.)
                for r in [parent,*v["rows"]]:
                    angle=max(r["rotation"],r["translation_axis"])
                    rows.append(dict(zip(KEYS,key,strict=True),method=r["method"],angle=angle,valid=v["valid"],
                                     rotation=r["rotation"],translation_axis=r["translation_axis"],model=json.dumps(r["model"]),
                                     omega=json.dumps(r["omega"]),degree0=v["degree"][0],degree1=v["degree"][1],
                                     fit_ms=r["fit_ms"],linearize_ms=v["linearize_ms"]))
                    if v["valid"]:
                        w=np.asarray(r["omega"]).reshape(2,3)
                        for side in (0,1):
                            exposures.append(dict(sequence=seq,stride=gap,pair=i,stamp=key[3+side],side=side,
                                      degree=v["degree"][side],method=r["method"],omega_x=w[side,0],omega_y=w[side,1],
                                      omega_z=w[side,2],gyro_error_rad=np.linalg.norm(w[side]-v["gyro"][side])))
    d=pd.DataFrame(rows)
    assert not d.duplicated(KEYS+["method"]).any()
    out=Path("results")/("rsvi_shared_exposure_"+args.split)
    out.mkdir(exist_ok=True,parents=True)
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    pd.DataFrame(counts).to_csv(out/"graphs.csv",index=False)
    stamps=pd.DataFrame(exposures)
    stamps.to_csv(out/"endpoint_errors.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    group=stamps.groupby(["sequence","method","stamp"])
    motion=group.gyro_error_rad.mean().rename("mean_endpoint_error").to_frame()
    fields=["omega_x","omega_y","omega_z"]
    centered=stamps[fields]-group[fields].transform("mean")
    stamps["scatter"]=np.square(centered).sum(axis=1)
    motion["rms_disagreement"]=group.scatter.mean().pow(.5)
    motion["degree"]=group.degree.first()
    motion["valid_occurrences"]=group.size()
    motion.to_csv(out/"exposures.csv")
    motion.groupby(["sequence","method"]).mean_endpoint_error.median().to_csv(out/"gyro_recordings.csv")
    bins={"all":np.ones(len(d),dtype=bool),"both_repeated":(d.degree0>1)&(d.degree1>1),
          "one_repeated":(d.degree0>1)^(d.degree1>1),"neither_repeated":(d.degree0==1)&(d.degree1==1)}
    scores=[]
    for band,mask in bins.items():
        for (seq,gap,method),g in d[mask].groupby(["sequence","stride","method"]):
            scores.append(dict(sequence=seq,stride=gap,method=method,band=band,pairs=len(g),failed=int((~g.valid).sum()),
                               median_rotation=g.rotation.median(),median_axis=g.translation_axis.median(),
                               **{f"auc{k}":auc(g.angle,k) for k in (5,10,20)}))
    s=pd.DataFrame(scores)
    s.to_csv(out/"recording_stride.csv",index=False)
    measures=["auc5","auc10","auc20"]
    recording=s.groupby(["band","method","sequence"])[measures].mean().reset_index()
    table=recording.groupby(["band","method"])[measures].mean().join(s.groupby(["band","method"]).pairs.sum())
    table.to_csv(out/"scores.csv")
    contrasts=[]
    for band,g in recording.groupby("band"):
        for metric in measures:
            wide=g.pivot(index="sequence",columns="method",values=metric)
            for ref in wide:
                if ref=="shared":continue
                diff=wide.shared-wide[ref]
                draws=np.random.default_rng(248).integers(len(diff),size=(5000,len(diff)))
                lo,hi=np.quantile(diff.to_numpy()[draws].mean(1),[.025,.975])
                contrasts.append(dict(band=band,metric=metric,baseline=ref,delta=diff.mean(),lo=lo,hi=hi,
                                      wins=int((diff>0).sum()),recordings=len(diff)))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    d.groupby("method")[["fit_ms","linearize_ms"]].median().to_csv(out/"cost.csv")
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    names=["two_image","averaged","shared","shuffled_association","measured_gyro"]
    w=recording.query("band=='all'").pivot(index="sequence",columns="method",values="auc5")
    for name in names:
        axes[0].plot(w.index,100*w[name],marker="o",label=name.replace("_"," "))
    g=motion.groupby(["sequence","method"]).mean_endpoint_error.median().unstack()
    for name in names[:-1]:
        axes[1].plot(g.index,1000*g[name],marker="o",label=name.replace("_"," "))
    axes[0].set(ylabel="Pose AUC@5° (%)",xlabel="Recording",xticks=w.index)
    axes[1].set(ylabel="Median angular displacement error (mrad)",xlabel="Recording",xticks=g.index)
    axes[0].legend(fontsize=7)
    fig.savefig(out/"recordings.png",dpi=165)
    print(table.loc["all"].round(4).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=("dev","confirm"))
    p.add_argument("--root",type=Path,default=Path("outputs/rsvi-shared-exposure"))
    report(p.parse_args())
