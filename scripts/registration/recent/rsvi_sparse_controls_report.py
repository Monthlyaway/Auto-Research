"""Join localization selection and affine-gradient controls to their fixed parents."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc
from rsvi_two_frame_report import IDS


def report(a):
    rows,cfgs=[],{}
    for family in a.families:
        tangent=family.startswith("tangent-")
        matcher=family.split("-")[-1] if tangent else "loma"
        parent={"branch":"bearings","loma":"loma","romav2":"romav2"}[matcher]
        for seq in a.sequences:
            for gap in (10,20):
                tag=f"seq{seq}/cam1/stride{gap}"
                path=a.root/("rsvi-"+family)/tag
                cfg=json.loads((path/"config.json").read_text())
                cfgs[family+"/"+tag]=cfg
                baseline=a.root/("rsvi-fit-"+parent)/tag
                expected=cfg["extractor"]["pairs"]
                assert json.loads((baseline/"config.json").read_text())["extractor"]["pairs"]==expected
                for i,ids in enumerate(expected):
                    new=json.loads((path/f"{i:03d}.json").read_text())
                    old=[v for v in json.loads((baseline/f"{i:03d}.json").read_text()) if v["method"] in ("pose_only","physical")]
                    combined=new+old
                    assert len(old)==2 and len({v["truth_available"] for v in combined})==1
                    keys=(seq,"cam1",gap,i,*[int(s.split("_")[1]) for s in ids])
                    for v in combined:
                        assert tuple(v[k] for k in IDS)==keys
                        r={**v,"family":family}
                        r["pipeline_ms"]=v["match_ms"]+v["ms"]+v["initial_solver_ms"]+v.get("prepare_ms",0.)
                        for key in ("model","omega"):
                            if key in r:r[key]=json.dumps(r[key])
                        rows.append(r)
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    (out/"configs.json").write_text(json.dumps(cfgs,indent=2)+"\n")
    d=pd.DataFrame(rows)
    d["angle"]=d[["rotation","translation_axis"]].max(axis=1)
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    scores=[]
    for (family,seq,gap,method),g in d.groupby(["family","sequence","stride","method"]):
        good=g.query("truth_available")
        assert len(g)==100
        scores.append(dict(family=family,sequence=seq,stride=gap,method=method,n_pairs=len(g),scored=len(good),
                    failures=int((~g.valid).sum()),n_acs=g.n_acs.median(),
                    **{f"auc{k}":auc(good.angle,k) for k in (5,10,20)}))
    scores=pd.DataFrame(scores)
    scores.to_csv(out/"scores.csv",index=False)
    stats=[]
    for family,part in scores.groupby("family"):
        for k in (5,10,20):
            wide=part.groupby(["sequence","method"])[f"auc{k}"].mean().unstack()
            for name in wide:
                for ref in ("physical","point","random_sparse","random_dense"):
                    if ref not in wide or name==ref:continue
                    delta=wide[name]-wide[ref]
                    q=[np.nan,np.nan]
                    if len(delta)>1:
                        ix=np.random.default_rng(248).integers(len(delta),size=(5000,len(delta)))
                        q=np.quantile(delta.to_numpy()[ix].mean(1),[.025,.975])
                    stats.append(dict(family=family,threshold=k,method=name,baseline=ref,auc=wide[name].mean(),
                        reference_auc=wide[ref].mean(),change=delta.mean(),recordings=len(wide),wins=int((delta>0).sum()),lo=q[0],hi=q[1]))
    pd.DataFrame(stats).to_csv(out/"contrasts.csv",index=False)
    agg={"pairs":("pair","size"),"fit_ms":("ms","median"),"pipeline_ms":("pipeline_ms","median"),"median_n":("n_acs","median")}
    if "gradient_check" in d:agg["gradient_max"]=("gradient_check","max")
    if "lk_fallback" in d:agg["lk_fallbacks"]=("lk_fallback","sum")
    d.groupby(["family","method","match_gpu"]).agg(**agg).to_csv(out/"timing.csv")
    fig,axes=plt.subplots(1,len(a.families),figsize=(max(6,3*len(a.families)),3.5),squeeze=False,layout="constrained")
    for ax,family in zip(axes[0],a.families,strict=True):
        v=scores[scores.family==family].groupby("method").auc5.mean().sort_values()
        v.plot.barh(ax=ax)
        ax.set(title=family,xlim=(0,1),ylabel="",xlabel="Pose AUC@5°")
    fig.savefig(out/"pose.png",dpi=160)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequences",type=int,nargs="+",required=True)
    p.add_argument("--families",nargs="+",required=True)
    p.add_argument("--root",type=Path,default=Path("outputs"))
    p.add_argument("--output",type=Path,required=True)
    report(p.parse_args())
