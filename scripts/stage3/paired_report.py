"""Verify paired live poses, both accuracy populations, and deployment stage costs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from openloris_office import digest
from rsvi_pose_report import auc

OUT = Path("results/stage3_paired_timing")
RUN = Path("outputs/stage3-paired-timing")
HOLDOUT = Path("outputs/stage3-uncertainty-pose/test")
FAST = Path("results/rsvi_forward_precision_holdout/pairs.csv.gz")
IDS = ["sequence","stride","pair","source_ns","target_ns"]
STAGES = ["decode_ms","match_ms","refine_weight_ms","initial_ms","fit_ms","wall_ms"]
AUC = ["auc5","auc10","auc20"]
ZIP = dict(method="gzip",mtime=0)


def collect():
    keys = pd.read_csv(OUT/"manifest.csv")
    config = json.loads((RUN/"config.json").read_text())
    assert digest(OUT/"manifest.csv")==config["manifest"]
    assert int((RUN/"complete").read_text())==len(keys)==100 and keys.camera.eq("cam1").all()
    rows = []
    for k in keys.itertuples(index=False):
        entry = json.loads((RUN/f"{k.sequence}-{k.stride}-{k.pair:03d}.json").read_text())
        assert [entry[c] for c in IDS]==[getattr(k,c) for c in IDS]
        assert {r["method"] for r in entry["rows"]}=={"student","fast"} and len(entry["rows"])==2
        for pos,r in enumerate(entry["rows"]):
            assert r["order"]==pos
            np.testing.assert_allclose(sum(r[c] for c in STAGES[:-1]),r["wall_ms"],atol=1e-8,rtol=0)
            rows.append(dict(**{c:entry[c] for c in IDS},**r))
    timed = pd.DataFrame(rows)
    assert timed.groupby(["sequence","stride","method","order"]).size().eq(5).all()
    rows = []
    for seq in range(6,11):
        for gap in (10,20):
            cell=HOLDOUT/f"seq{seq}/cam1/stride{gap}"
            assert int((cell/"fit.complete").read_text())==100
            assert json.loads((cell/"predict.json").read_text())["checkpoints"]==config["weights"]
            for i in range(100):
                entry=json.loads((cell/f"{i:03d}.json").read_text())
                assert entry["truth"]
                stamps=[int(s.split("_")[1]) for s in entry["ids"]]
                assert [f"seq{seq}_{v}" for v in stamps]==entry["ids"]
                for r in entry["rows"]:
                    rows.append(dict(sequence=seq,stride=gap,pair=i,source_ns=stamps[0],target_ns=stamps[1],
                                     method="student" if r["method"]=="ensemble" else r["method"],
                                     angle=r["angle"],valid=r["valid"],n_fit=entry["n"],model=json.dumps(r["model"])))
    all_student=pd.DataFrame(rows)
    fast=pd.read_csv(FAST).query("preset=='fast' and mode=='target_cov'").copy()
    fast["method"]="fast"
    fast["n_fit"]=500
    full=pd.concat((all_student,fast[all_student.columns]),ignore_index=True)
    assert full.groupby("method").size().eq(1000).all() and not full.duplicated(IDS+["method"]).any()
    comparison=full[full.method.isin(("student","fast"))]
    assert (comparison.groupby(IDS).size()==2).all()
    timed=timed.merge(comparison[IDS+["method","angle","valid","model","n_fit"]],on=IDS+["method"],
                      suffixes=("","_archive"),validate="one_to_one")
    assert len(timed)==200 and (timed.valid==timed.valid_archive).all() and (timed.n_fit==timed.n_fit_archive).all()
    timed["abs_angle_replay_deg"]=(timed.angle-timed.angle_archive).abs()
    timed["max_abs_pose_replay"]=[np.max(np.abs(np.array(v)-np.array(json.loads(u)))) if v is not None else 0.
                                  for v,u in zip(timed.model,timed.model_archive,strict=True)]
    assert timed.abs_angle_replay_deg.max()<1e-6 and timed.max_abs_pose_replay.max()<1e-8
    timed["model"]=timed.model.map(json.dumps)
    timed=timed.drop(columns=["angle_archive","valid_archive","model_archive","n_fit_archive"])
    return config,timed,full


def report():
    config,timed,full=collect()
    costs=[]
    for method,g in timed.groupby("method"):
        for stage in STAGES:
            costs.append(dict(method=method,stage=stage,pairs=len(g),median_ms=g[stage].median(),p90_ms=g[stage].quantile(.9)))
    stages=pd.DataFrame(costs)
    stages.to_csv(OUT/"stage_times.csv",index=False)
    timed.to_csv(OUT/"pairs.csv.gz",index=False,compression=ZIP)
    full.to_csv(OUT/"full_holdout.csv.gz",index=False,compression=ZIP)
    (OUT/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    cells=[]
    summary=[]
    for group,df in (("live100",timed),("holdout1000",full)):
        for (method,seq,gap),part in df.groupby(["method","sequence","stride"]):
            assert len(part)==(10 if group=="live100" else 100)
            cells.append(dict(population=group,method=method,sequence=seq,stride=gap,n=len(part),
                              **{f"auc{k}":auc(part.angle,k) for k in (5,10,20)}))
        for method,part in df.groupby("method"):
            block=pd.DataFrame([r for r in cells if r["method"]==method and r["population"]==group])
            scores=block[AUC].mean().to_dict()
            summary.append(dict(population=group,method=method,pairs=len(part),failures=int((~part.valid).sum()),
                          min_points=part.n_fit.min(),median_points=part.n_fit.median(),max_points=part.n_fit.max(),
                          **scores,**{f"pooled_auc{k}":auc(part.angle,k) for k in (5,10,20)},
                          median_ms=part.wall_ms.median() if group=="live100" else None,
                          p90_ms=part.wall_ms.quantile(.9) if group=="live100" else None))
    table=pd.DataFrame(summary)
    cells=pd.DataFrame(cells)
    table.to_csv(OUT/"summary.csv",index=False)
    cells.to_csv(OUT/"recording_stride.csv",index=False)
    contrasts=[]
    # Exactly enumerate all five-recording cluster bootstrap resamples.
    ix=np.indices((5,)*5).reshape(5,-1).T
    for group,g in cells.groupby("population"):
        for metric in AUC:
            wide=g.groupby(["sequence","method"])[metric].mean().unstack()
            for base in (["fast","raw","correction","covariance","shuffled"] if group=="holdout1000" else ["fast"]):
                delta=(wide.student-wide[base]).to_numpy()
                lo,hi=np.quantile(delta[ix].mean(1),[.025,.975])
                contrasts.append(dict(population=group,metric=metric,method="student",baseline=base,
                                      gain=delta.mean(),lo=lo,hi=hi,recordings_won=(delta>0).sum()))
    pd.DataFrame(contrasts).to_csv(OUT/"contrasts.csv",index=False)
    ms=timed.pivot(index=IDS,columns="method",values="wall_ms")
    difference=ms.student-ms.fast
    paired=dict(pairs=len(ms),fast_faster=int((difference>0).sum()),median_paired_difference_ms=difference.median(),
                ratio_of_median_times=ms.student.median()/ms.fast.median(),median_paired_ratio=(ms.student/ms.fast).median())
    pd.DataFrame([paired]).to_csv(OUT/"paired_latency.csv",index=False)
    fig,ax=plt.subplots(1,2,figsize=(8.6,3.6),layout="constrained")
    for method,color in (("student","#ab5528"),("fast","#256895")):
        v=np.sort(timed[timed.method==method].wall_ms)
        ax[0].step(v,np.arange(1,101)/100,where="post",label=method,color=color)
        g=table.query("population=='holdout1000' and method==@method").iloc[0]
        x=ms[method].median()
        ax[1].scatter(x,100*g.auc5,label=method,color=color,s=45)
        ax[1].hlines(100*g.auc5,x,ms[method].quantile(.9),color=color)
    ax[0].set(xlabel="End-to-end latency (ms)",ylabel="Fraction of 100 image pairs",ylim=(0,1.03))
    ax[0].legend(frameon=False)
    ax[1].set(xlabel="4090 D latency (median to P90, ms)",ylabel="1,000-pair pose AUC@5° (%)",ylim=(55,61))
    fig.savefig(OUT/"paired.png",dpi=160)
    print(table[table.method.isin(("student","fast","raw","correction","covariance","shuffled"))].round(5).to_string(index=False))
    print(paired)


if __name__=="__main__":report()
