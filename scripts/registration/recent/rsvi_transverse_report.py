"""Compare deployable transverse motion, zero motion and measured motion on common pairs."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc
from rsvi_two_frame_report import IDS


def report(a):
    rows, motions, configs = [], [], {}
    for seq in a.sequences:
        for gap in (10,20):
            tag=f"seq{seq}/cam1/stride{gap}"
            folder=a.root/f"rsvi-transverse-{a.mode}"/tag
            cfg=json.loads((folder/"config.json").read_text())
            configs[tag]=cfg
            pairs=cfg["parent"]["extractor"]["pairs"]
            oracle=a.root/f"rsvi-translation-{a.mode}"/tag
            if a.mode!="romav2":
                assert json.loads((oracle/"config.json").read_text())["fit"]==cfg["parent"]
            assert len(pairs)==len(set(map(tuple,pairs)))==100
            for i,ids in enumerate(pairs):
                key=(seq,"cam1",gap,i,*[int(s.split("_")[1]) for s in ids])
                records=json.loads((folder/f"{i:03d}.json").read_text())
                assert {v["method"] for v in records}=={"physical","transverse","half_prior","shuffled"}
                avail=True
                if a.mode!="romav2":
                    result=json.loads((oracle/f"{i:03d}.json").read_text())
                    avail=result["diagnostic"]["oracle_available"]
                    known=next(v for v in result["fits"] if v["kind"]=="known")
                    known.update(method="known",truth_available=result["diagnostic"]["truth_available"])
                    records.append(known)
                assert len({v["truth_available"] for v in records})==1
                for v in records:
                    assert tuple(v[k] for k in IDS)==key
                    v["oracle_available"]=avail if a.mode!="romav2" else None
                    if "true_norm" in v:
                        for end in range(2):
                            motions.append(dict(**dict(zip(IDS,key,strict=True)),method=v["method"],endpoint=end,
                                **{k:v[k][end] for k in ("cosine","true_norm","estimated_norm","displacement_error")}))
                    for col in ("true_norm","estimated_norm","cosine","displacement_error","model","omega","displacement","objectives"):
                        if col in v:
                            v[col]=json.dumps(v[col])
                    rows.append(v)
    d=pd.DataFrame(rows)
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    (out/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    assert np.isfinite(d[["rotation","translation_axis"]]).all().all()
    d["angle"]=d[["rotation","translation_axis"]].max(axis=1)
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    scores=[]
    for (seq,gap,method),group in d.groupby(["sequence","stride","method"]):
        for support in (["center","oracle"] if a.mode!="romav2" else ["center"]):
            if method=="known" and support=="center":continue
            v=group[group.truth_available]
            if support=="oracle":v=v[v.oracle_available]
            scores.append(dict(sequence=seq,stride=gap,method=method,support=support,scored=len(v),selected=len(group),
                failures=int((~v.valid).sum()),**{f"auc{k}":auc(v.angle,k) for k in (5,10,20)}))
    s=pd.DataFrame(scores)
    s.to_csv(out/"scores.csv",index=False)
    stats=[]
    for support,group in s.groupby("support"):
        for k in (5,10,20):
            w=group.groupby(["sequence","method"])[f"auc{k}"].mean().unstack()
            for name in w:
                if name=="physical":continue
                delta=w[name]-w.physical
                ci=[np.nan,np.nan]
                if len(delta)>1:
                    idx=np.random.default_rng(248).integers(len(delta),size=(5000,len(delta)))
                    ci=np.quantile(delta.to_numpy()[idx].mean(1),[.025,.975])
                headroom=(w.known-w.physical).mean() if "known" in w else np.nan
                stats.append(dict(support=support,threshold=k,method=name,auc=w[name].mean(),base=w.physical.mean(),
                    change=delta.mean(),lo=ci[0],hi=ci[1],wins=int((delta>0).sum()),recordings=len(delta),
                    fraction_of_oracle=delta.mean()/headroom if abs(headroom)>1e-10 else np.nan))
    pd.DataFrame(stats).to_csv(out/"contrasts.csv",index=False)
    m=pd.DataFrame(motions)
    m["magnitude"]=pd.cut(m.true_norm,[-np.inf,.01,.05,.2,np.inf],labels=["<.01",".01–.05",".05–.20",">=.20"],right=False)
    m.groupby(["method","magnitude"],observed=True).agg(endpoints=("endpoint","size"),cosine=("cosine","median"),
        true_norm=("true_norm","median"),estimated_norm=("estimated_norm","median"),
        displacement_error=("displacement_error","median")).to_csv(out/"velocity.csv")
    d.groupby(["method","match_gpu"],dropna=False).agg(pairs=("pair","size"),fit_ms=("ms","median"),
        match_ms=("match_ms","median"),initial_ms=("initial_solver_ms","median")).to_csv(out/"timing.csv")
    p=s[s.support==("oracle" if a.mode!="romav2" else "center")].groupby(["sequence","method"]).auc5.mean().unstack()
    fig,ax=plt.subplots(figsize=(max(6,.9*len(p)),3.4),layout="constrained")
    p.plot.bar(ax=ax,rot=0)
    ax.set(xlabel="Recording",ylabel="Pose AUC@5°",ylim=(0,1))
    ax.legend(fontsize=7,ncol=3)
    fig.savefig(out/"pose.png",dpi=160)
    print(p.round(3).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["release","duration","romav2"],required=True)
    p.add_argument("--root",type=Path,default=Path("outputs"))
    p.add_argument("--sequences",nargs="+",type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    report(p.parse_args())
