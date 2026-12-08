"""Score the frozen Bonn relative pose predictions with exact frame and calibration support."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fetch_bonn import DYNAMIC
from rsvi_pose_report import auc


def report(a):
    rows,cfgs=[],{}
    selections={}
    for family in a.matchers:
        root=a.root/("bonn-rs" if family=="loma" else "bonn-rs-romav2")
        for seq in a.sequences:
            for gap in (10,20):
                tag=f"{seq}/stride{gap}"
                folder=root/tag
                manifest=json.loads((folder/"selection.json").read_text())
                assert selections.setdefault(tag,manifest)==manifest
                if int((folder/"solve.complete").read_text())!=len(manifest["pairs"]):raise ValueError(folder)
                cfgs[family+"/"+tag]={s:json.loads((folder/(s+"-config.json")).read_text()) for s in ("match","solve")}
                for i,pair in enumerate(manifest["pairs"]):
                    vals=json.loads((folder/f"{i:03d}.json").read_text())
                    assert len({v["method"] for v in vals})==len(vals)==7
                    for v in vals:
                        assert [v["source"],v["target"]]==[pair["source"],pair["target"]]
                        for k in ("model","omega"):
                            if k in v:v[k]=json.dumps(v[k])
                        rows.append(dict(sequence=seq,stride=gap,pair=i,source_time=pair["timestamps"][0],target_time=pair["timestamps"][1],
                            matcher=family,baseline_m=pair["baseline_m"],orthogonality=pair["ortho_fro"],projection=pair["projection_fro"],
                            match_gpu=cfgs[family+"/"+tag]["match"]["gpu"],**v))
    d=pd.DataFrame(rows)
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    (out/"configs.json").write_text(json.dumps(cfgs,indent=2)+"\n")
    selection={k:{**v,"pairs":[{f:p[f] for f in ("source","target","timestamps","images")} for p in v["pairs"]]} for k,v in selections.items()}
    (out/"selection.json").write_text(json.dumps(selection,indent=2)+"\n")
    d["angle"]=d[["rotation","translation_axis"]].max(axis=1)
    assert np.isfinite(d.angle).all()
    d["sum_ms"]=d.match_ms+d.initial_ms+d.ms
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    scores=[]
    for (family,seq,gap,method),g in d.groupby(["matcher","sequence","stride","method"]):
        scores.append(dict(matcher=family,sequence=seq,stride=gap,method=method,pairs=len(g),failures=int((~g.valid).sum()),
                           median_baseline_m=g.baseline_m.median(),median_rot=g.rotation.median(),median_axis=g.translation_axis.median(),
                           median_match_count=g.n_acs.median(),min_match_count=g.n_acs.min(),max_ortho_fro=g.orthogonality.max(),
                           max_projection_fro=g.projection.max(),**{f"auc{k}":auc(g.angle,k) for k in (5,10,20)}))
    s=pd.DataFrame(scores)
    s.to_csv(out/"scores.csv",index=False)
    contrasts=[]
    for family,part in s.groupby("matcher"):
        for k in (5,10,20):
            w=part.groupby(["sequence","method"])[f"auc{k}"].mean().unstack()
            for name in ("physical","physical_gs","pose_only"):
                for ref in ("7ac_affine_lm","7ac_example","permuted","gs_example"):
                    delta=w[name]-w[ref]
                    interval=[np.nan,np.nan]
                    if len(w)>1:
                        ix=np.random.default_rng(248).integers(len(w),size=(5000,len(w)))
                        interval=np.quantile(delta.to_numpy()[ix].mean(1),[.025,.975])
                    contrasts.append(dict(matcher=family,threshold=k,method=name,baseline=ref,auc=w[name].mean(),base_auc=w[ref].mean(),
                        n_recordings=len(w),change=delta.mean(),lo=interval[0],hi=interval[1],wins=int((delta>0).sum())))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    d.groupby(["matcher","method","match_gpu"])[["match_ms","initial_ms","ms","sum_ms"]].median().to_csv(out/"timing.csv")
    fig,axes=plt.subplots(len(a.matchers),1,figsize=(max(6,.42*len(a.sequences)),3*len(a.matchers)),squeeze=False,layout="constrained")
    for ax,family in zip(axes[:,0],a.matchers,strict=True):
        wide=s[s.matcher==family].groupby(["sequence","method"]).auc5.mean().unstack()
        wide[["7ac_affine_lm","pose_only","physical","physical_gs"]].plot.bar(ax=ax,rot=45 if len(wide)>3 else 0)
        ax.set(title=family,xlabel="",ylabel="Pose AUC@5°",ylim=(0,1));ax.legend(fontsize=7,ncol=4)
    fig.savefig(out/"pose.png",dpi=160)
    print(s.pivot(index=["matcher","sequence","stride"],columns="method",values="auc5").round(3).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequences",nargs="+",default=DYNAMIC)
    p.add_argument("--matchers",nargs="+",choices=["loma","romav2"],default=["loma","romav2"])
    p.add_argument("--root",type=Path,default=Path("outputs"))
    p.add_argument("--output",type=Path,required=True)
    report(p.parse_args())
