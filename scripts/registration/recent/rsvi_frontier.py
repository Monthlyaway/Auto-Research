"""Compare four release-speed/solver combinations to the trained sparse pipelines."""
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
    expected={f"{s}_{i}" for s,i in cfg["model_settings"]}
    student=a.results/"rsvi_student_holdout/pairs.csv.gz"
    reference=pd.read_csv(student,usecols=IDS).drop_duplicates().sort_values(IDS).reset_index(drop=True)
    rows=[]
    for seq in range(6,11):
        for gap in (10,20):
            cell=a.root/f"seq{seq}/cam1/stride{gap}"
            assert int((cell/"complete").read_text())==100
            for i in range(100):
                p=json.loads((cell/f"{i:03d}.json").read_text())
                assert (p["sequence"],p["gap"],p["i"])==(seq,gap,i)
                assert len(p["rows"])==4 and {r["method"] for r in p["rows"]}==expected
                stamps=[int(s.split("_")[1]) for s in p["ids"]]
                key=dict(zip(IDS,(seq,"cam1",gap,i,*stamps),strict=True))
                for row in p["rows"]:
                    for initial in (False,True):
                        prefix="initial_" if initial else ""
                        m=row[prefix+"model"]
                        ms=row["wall_ms"]-row["fit_ms"] if initial else row["wall_ms"]
                        r,t=row[prefix+"rotation"],row[prefix+"translation_axis"]
                        rows.append(dict(key,method=row["method"]+("_initial" if initial else ""),valid=m is not None,
                                         model=json.dumps(m),angle=max(r,t),rotation=r,translation_axis=t,
                                         wall_ms=ms,match_ms=row["match_ms"],initial_ms=row["initial_ms"],fit_ms=0. if initial else row["fit_ms"]))
    d=pd.DataFrame(rows)
    for _,g in d.groupby("method"):
        pd.testing.assert_frame_equal(reference,g[IDS].sort_values(IDS).reset_index(drop=True))
    cells=[]
    for (seq,gap,name),g in d.groupby(["sequence","stride","method"]):
        cells.append(dict(sequence=seq,stride=gap,method=name,failures=int((~g.valid).sum()),
                          **{f"auc{k}":auc(g.angle,k) for k in (5,10,20)}))
    allcells=pd.concat([pd.read_csv(a.results/"rsvi_student_main/recording_stride.csv"),pd.DataFrame(cells)],ignore_index=True)
    timings=pd.read_csv(a.results/"rsvi_deployed_latency/timing.csv")
    seed47,=allcells[allcells.method.str.startswith("seed47-")].method.unique()
    timings["method"]=timings.method.replace({"single47":seed47})
    timings=timings.rename(columns={"wall_ms_p50":"median_ms","wall_ms_p90":"p90_ms"})
    same=d[d.pair%10==0]
    costs=same.groupby("method").wall_ms.agg(median_ms="median",p90_ms=lambda s:s.quantile(.9))
    costs["gpu"]=cfg["gpu"]
    timings=pd.concat([timings[["method","gpu","median_ms","p90_ms"]],costs.reset_index()],ignore_index=True)
    assert timings.gpu.nunique()==1 and same.groupby("method").size().eq(100).all()
    s=allcells.groupby("method")[["auc5","auc10","auc20"]].mean().join(timings.set_index("method"))
    stats=[]
    for k in (5,10,20):
        w=allcells.groupby(["sequence","method"])[f"auc{k}"].mean().unstack()
        for method in ("ensemble_both",seed47,"p2p_confident","romav2_physical"):
            for baseline in sorted(set(d.method)):
                diff=(w[method]-w[baseline]).to_numpy()
                ix=np.random.default_rng(248).integers(5,size=(5000,5))
                lo,hi=np.quantile(diff[ix].mean(1),[.025,.975])
                stats.append(dict(threshold=k,method=method,baseline=baseline,gain=diff.mean(),lo=lo,hi=hi,wins=int((diff>0).sum())))
    out=a.results/"rsvi_student_frontier"
    out.mkdir(exist_ok=True)
    (out/"config.json").write_text(json.dumps(cfg,indent=2)+"\n")
    d.to_csv(out/"fast_dense_pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    allcells.to_csv(out/"recording_stride.csv",index=False)
    s.to_csv(out/"frontier.csv")
    pd.DataFrame(stats).to_csv(out/"contrasts.csv",index=False)
    fig,ax=plt.subplots(figsize=(8.9,4.8),layout="constrained")
    for setting,color in (("turbo","#407fa3"),("fast","#c06a33")):
        for init,marker in (("5pt","o"),("7ac","s")):
            name=f"{setting}_{init}"
            raw,fit=s.loc[name+"_initial"],s.loc[name]
            ax.plot([raw.median_ms,fit.median_ms],[100*raw.auc5,100*fit.auc5],color=color,lw=1.3)
            ax.scatter(raw.median_ms,100*raw.auc5,marker=marker,facecolors="white",edgecolors=color,zorder=3)
            ax.scatter(fit.median_ms,100*fit.auc5,marker=marker,color=color,label=f"RoMa v2 {setting} + {init}",zorder=3)
    alternatives=(("p2p_confident","Patch2Pix","^"),(seed47,"Student, one seed","v"),
                  ("ensemble_both","Student, three seeds","x"),("romav2_physical","RoMa v2 precise","D"),
                  ("loma_physical","Sparse + angular fit","+"),("lk_updated","Sparse + LK","P"),
                  ("loma_affine_lm","Sparse + affine LM","*"))
    for method,label,marker in alternatives:
        r=s.loc[method]
        ax.scatter(r.median_ms,100*r.auc5,marker=marker,s=55,label=label,zorder=4)
    ax.set(xlabel="End-to-end latency on RTX 4090 D (median ms, 100 pairs)",ylabel="Pose AUC@5° (%, 1,000 pairs)")
    ax.legend(loc="center left",bbox_to_anchor=(1.,.5),fontsize=8,frameon=False)
    ax.margins(x=.06,y=.09)
    ax.text(.01,.98,"Open markers show the dense initializer alone",transform=ax.transAxes,va="top",fontsize=8)
    fig.savefig(out/"frontier.png",dpi=165)
    print(s.dropna().sort_values("median_ms").round(3).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs/rsvi-fast-dense"))
    p.add_argument("--results",type=Path,default=Path("results"))
    report(p.parse_args())
