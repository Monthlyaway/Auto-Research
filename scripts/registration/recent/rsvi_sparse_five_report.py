"""Compare sparse and dense end-to-end pipelines with matching five-point budgets."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc
from rsvi_two_frame_report import IDS


def report(a):
    cfg=json.loads((a.root/"config.json").read_text())
    expected={v[0] for v in cfg["methods"]}
    parent=pd.read_csv("results/rsvi_student_holdout/pairs.csv.gz",usecols=IDS).drop_duplicates().sort_values(IDS).reset_index(drop=True)
    rows=[]
    for seq in range(6,11):
        for gap in (10,20):
            cell=a.root/f"seq{seq}/cam1/stride{gap}"
            assert int((cell/"complete").read_text())==100
            for i in range(100):
                obj=json.loads((cell/f"{i:03d}.json").read_text())
                assert (obj["sequence"],obj["gap"],obj["i"])==(seq,gap,i)
                assert len(obj["rows"])==4 and {r["method"] for r in obj["rows"]}==expected
                stamps=[int(s.split("_")[1]) for s in obj["ids"]]
                keys=dict(zip(IDS,(seq,"cam1",gap,i,*stamps),strict=True))
                for r in obj["rows"]:
                    rows.append(dict(keys,**dict(r,model=json.dumps(r["model"]),initial_model=json.dumps(r["initial_model"])),
                              valid=r["model"] is not None,angle=max(r["rotation"],r["translation_axis"]),
                              initial_angle=max(r["initial_rotation"],r["initial_translation_axis"])))
    d=pd.DataFrame(rows)
    for _,g in d.groupby("method"):
        pd.testing.assert_frame_equal(parent,g[IDS].sort_values(IDS).reset_index(drop=True))
    basetable=pd.read_csv("results/rsvi_student_frontier/frontier.csv").set_index("method")
    assert set(basetable.gpu.dropna())=={cfg["gpu"]}
    cells=[]
    for (seq,gap,method),g in d.groupby(["sequence","stride","method"]):
        for label,errors in ((method,g.angle),(method+"_initial",g.initial_angle)):
            cells.append(dict(sequence=seq,stride=gap,method="sparse5_"+label,
                              **{f"auc{k}":auc(errors,k) for k in (5,10,20)}))
    s=pd.DataFrame(cells)
    costs=d[d.pair.isin(cfg["timing_indices"])].groupby("method")
    assert costs.size().eq(100).all()
    timing=costs[["decode_ms","match_ms","revise_ms","initial_ms","fit_ms","wall_ms"]].median()
    timing["median_ms"]=timing.wall_ms
    timing["p90_ms"]=costs.wall_ms.quantile(.9)
    timing.index="sparse5_"+timing.index
    timing["gpu"]=cfg["gpu"]
    scores=s.groupby("method")[["auc5","auc10","auc20"]].mean().join(timing[["median_ms","p90_ms","gpu"]])
    table=pd.concat([scores,basetable])
    recordings=pd.concat([s,pd.read_csv("results/rsvi_student_frontier/recording_stride.csv")],ignore_index=True)
    comp=[]
    masks=np.random.default_rng(248).integers(5,size=(5000,5))
    for k in (5,10,20):
        w=recordings.groupby(["sequence","method"])[f"auc{k}"].mean().unstack()
        for method in sorted(timing.index):
            for ref in ("fast_5pt","fast_7ac","turbo_5pt","romav2_physical","ensemble_both","seed47-epoch05","p2p_confident",
                        "sparse5_raw","sparse5_single47","sparse5_single47_revised_start"):
                if method==ref:continue
                delta=(w[method]-w[ref]).to_numpy()
                lo,hi=np.quantile(delta[masks].mean(1),[.025,.975])
                comp.append(dict(method=method,baseline=ref,threshold=k,gain=delta.mean(),lo=lo,hi=hi,wins=int((delta>0).sum())))
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    (out/"config.json").write_text(json.dumps(cfg,indent=2)+"\n")
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    recordings.to_csv(out/"recording_stride.csv",index=False)
    timing.to_csv(out/"stage_ms.csv")
    table.to_csv(out/"frontier.csv")
    pd.DataFrame(comp).to_csv(out/"contrasts.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.6),layout="constrained",sharex=True)
    methods=[("fast_5pt","RoMa v2 fast, 5pt"),("turbo_5pt","RoMa v2 turbo, 5pt"),("romav2_physical","RoMa v2 precise, 7-AC"),
             ("sparse5_raw","Raw sparse, 5pt"),("sparse5_single47","One student, raw 5pt start"),
             ("sparse5_single47_revised_start","One student, revised 5pt start"),("sparse5_ensemble","Three students, 5pt"),
             ("ensemble_both","Three students, 7-AC"),("p2p_confident","Patch2Pix, 7-AC")]
    for ax,k in zip(axes,(5,20),strict=True):
        for name,label in methods:
            r=table.loc[name]
            ax.scatter(r.median_ms,100*r[f"auc{k}"],label=label,s=34,alpha=.85)
        ax.set(xlabel="RTX 4090 D end-to-end latency (median ms)",ylabel=f"Pose AUC@{k}° (%)")
    axes[-1].legend(loc="center left",bbox_to_anchor=(1.,.5),fontsize=7,frameon=False)
    fig.savefig(out/"frontier.png",dpi=165)
    print(table.loc[[name for name,_ in methods]].round(3).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs/rsvi-sparse-five"))
    p.add_argument("--output",type=Path,default=Path("results/rsvi_student_fivepoint"))
    report(p.parse_args())
