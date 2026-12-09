"""Measure pose changes at fixed native observations and total correspondence weight."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc


def report(a):
    rows,configs = [],{}
    for seq in a.sequences:
        folder = a.root/f"seq{seq}"
        assert (folder/"complete").read_text().strip()=="320"
        cfg = json.loads((folder/"config.json").read_text())
        configs[seq] = cfg
        for i,p in enumerate(cfg["native"]["selection"]["pairs"]):
            values = json.loads((folder/f"{i:03d}.json").read_text())
            seen = {v["method"] for v in values}
            assert len(seen)==len(values)==9+(i==0)
            assert len({v["truth_available"] for v in values})==1
            for r in values:
                assert (r["sequence"],r["pair"],r["trial"])==(seq,i,0) and all(r[k]==v for k,v in p.items())
                r["angle"]=max(r["rotation"],r["translation_axis"])
                r["pipeline_ms"]=r["match_ms"]+r["initial_ms"]+r["fit_ms"]
                r["match_gpu"]=cfg["native"]["matcher"]["gpu"]
                if r.get("omega"):
                    r["omega_norm"]=np.linalg.norm(r["omega"],axis=1).mean()
                    r["omega"]=json.dumps(r["omega"])
                r["model"]=json.dumps(r["model"])
                rows.append(r)
    d = pd.DataFrame(rows)
    assert np.isfinite(d[["rotation","translation_axis"]]).all().all()
    out = a.output
    out.mkdir(parents=True,exist_ok=True)
    (out/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    cells=[]
    for (seq,gap,method),g in d[d.method!="reference_replay"].groupby(["sequence","gap","method"]):
        assert len(g)==64
        v=g[g.truth_available]
        cells.append(dict(sequence=seq,gap=gap,method=method,selected=len(g),scored=len(v),
                     failures=int((~v.valid).sum()),median_rotation=v.rotation.median(),median_axis=v.translation_axis.median(),
                     **{f"auc{k}":auc(v.angle,k) for k in (5,10,20)}))
    s=pd.DataFrame(cells)
    s.to_csv(out/"scores.csv",index=False)
    contrasts=[]
    for gap,g in s.groupby("gap"):
        for k in (5,10,20):
            w=g.pivot(index="sequence",columns="method",values=f"auc{k}")
            for method,ref in [("effective500","native_physical_5000"),("effective500","native_physical_500"),
                   ("subset_effective5000","native_physical_500"),("subset_effective5000","native_physical_5000"),
                   ("grid_effective500","effective500"),("far_effective500","far_physical_5000"),
                   ("far_effective500","far_5pt"),("effective500","native_5pt")]:
                delta=(w[method]-w[ref]).to_numpy()
                ix=np.random.default_rng(248).integers(len(w),size=(5000,len(w)))
                ci=np.quantile(delta[ix].mean(axis=1),[.025,.975]) if len(w)>1 else (np.nan,np.nan)
                contrasts.append(dict(gap=gap,threshold=k,method=method,baseline=ref,auc=w[method].mean(),base=w[ref].mean(),
                    gain=delta.mean(),wins=int((delta>0).sum()),lo=ci[0],hi=ci[1],recordings=len(w)))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    d.groupby(["match_gpu","gap","method"])[["match_ms","initial_ms","fit_ms","pipeline_ms","omega_norm","occupied_cells"]].median().to_csv(out/"timing.csv")
    w=s.groupby(["gap","method"]).auc5.mean().unstack()
    fig,ax=plt.subplots(figsize=(7.8,4.2),layout="constrained")
    for label in ("native_physical_5000","effective500","grid_effective500","native_physical_500","subset_effective5000","native_5pt"):
        ax.plot(w.index,w[label],marker="o",label=label)
    ax.set(xlabel="Frame gap",ylabel="Recording-macro pose AUC@5°",ylim=(0,1),xscale="log")
    ax.set_xticks(w.index, w.index.astype(str))
    ax.legend(fontsize=8,ncol=2)
    fig.savefig(out/"density.png",dpi=170)
    print(w.round(3).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs/rsvi-density"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--sequences",type=int,nargs="+",required=True)
    report(p.parse_args())
