"""Score spatial model selection with fixed candidates, including its oracle ceiling."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc


def read(path):
    return json.loads(path.read_text())


def candidates(root,dataset,scene,gap,i,key):
    if dataset=="office":
        r=read(root/"openloris-solvers"/scene/f"{i:03d}.json")
        assert r["pair"]["images"]==key
        truth=np.array(read(root/"openloris-rs"/scene/"targets.json")["relative"][i]["nominal"])
        t=truth[:3,3]
        baseline=np.linalg.norm(t)
        out={}
        for v in r["rows"]:
            if v["method"] not in ("physical_500","central_500","magsac_5pt","upright_planar_2pt"):continue
            rot,axis=180.,180.
            if v["valid"] and baseline>1e-8:
                m=np.asarray(v["model"])
                rot=np.rad2deg(np.arccos(np.clip((np.trace(m[:3]@truth[:3,:3].T)-1)/2,-1.,1.)))
                axis=np.rad2deg(np.arccos(np.clip(abs(t@m[3])/baseline/np.linalg.norm(m[3]),0,1)))
            name={"physical_500":"physical","central_500":"central"}.get(v["method"],v["method"])
            out[name]=dict(rotation=rot,axis=axis,valid=v["valid"],ms=r["match_ms"]+v["initial_ms"]+v["ms"])
        return out,baseline>1e-8
    if dataset=="tum":
        rows=read(root/"rsvi-far-gap-solvers"/scene/f"{i:03d}.json")
        assert all([r["source_ns"],r["target_ns"]]==key and r["gap"]==gap for r in rows)
        vals={r["method"]:r for r in rows if r["trial"]==0 and (r["budget"]==500 or r["method"]=="native_5pt")}
        records={"central":vals["pose_only"],"physical":vals["physical"],"far_5pt":vals["native_5pt"]}
        truth=vals["pose_only"]["truth_available"]
    else:
        vals={r["method"]:r for r in read(root/"bonn-rs-romav2"/scene/f"stride{gap}"/f"{i:03d}.json")}
        assert all([r["source"],r["target"]]==key for r in vals.values())
        records={"central":vals["pose_only"],"physical":vals["physical"],"7ac_affine_lm":vals["7ac_affine_lm"]}
        truth=True
    return {name:dict(rotation=v["rotation"],axis=v["translation_axis"],valid=v["valid"],
                ms=v["match_ms"]+v["initial_ms"]+(v["fit_ms"] if dataset=="tum" else v["ms"])) for name,v in records.items()},truth


def report(a):
    rows,configs=[],{}
    for scene in a.scenes:
        for gap in ((10,20) if a.dataset=="bonn" else (None,)):
            folder=a.root/"rsvi-spatial-gate"/a.dataset/scene
            if gap:folder=folder/f"stride{gap}"
            count=int((folder/"complete").read_text())
            configs[str(folder)]=read(folder/"config.json")
            for i in range(count):
                v=read(folder/f"{i:03d}.json")
                assert v["dataset"]==a.dataset and v["scene"]==scene and v["pair"]==i and (not gap or v["gap"]==gap)
                base,truth=candidates(a.root,a.dataset,scene,v["gap"],i,v["key"])
                errors={s:max(x["rotation"],x["axis"]) for s,x in base.items()}
                choices={s:(s,0.) for s in base}
                choices["oracle"]=(min(("central","physical"),key=errors.get),0.)
                for name,f in v["folds"].items():
                    choices[name+"_1se"]=("physical" if f["choose_physical"] else "central",f["ms"])
                    choices[name+"_zero"]=("physical" if f["choose_zero_threshold"] else "central",f["ms"])
                for name,(selected,extra) in choices.items():
                    r=base[selected]
                    split=v["folds"].get(name.partition("_")[0],{})
                    rows.append(dict(scene=scene,gap=v["gap"],pair=i,key=json.dumps(v["key"]),method=name,
                            selected=selected,truth_available=truth,angle=errors[selected],rotation=r["rotation"],axis=r["axis"],
                            valid=r["valid"],cv_ms=extra,pipeline_ms=r["ms"]+extra,gain=split.get("mean"),se=split.get("se")))
    d=pd.DataFrame(rows)
    out=a.output
    out.mkdir(exist_ok=True,parents=True)
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    cells=[]
    for (scene,gap,name),g in d.groupby(["scene","gap","method"]):
        v=g[g.truth_available]
        cells.append(dict(scene=scene,gap=gap,method=name,pairs=len(g),scored=len(v),rot=v.rotation.median(),axis=v.axis.median(),
                          failed=int((~v.valid).sum()),chose_physical=(g.selected=="physical").mean(),
                          **{f"auc{k}":auc(v.angle,k) for k in (5,10,20)}))
    s=pd.DataFrame(cells)
    s.to_csv(out/"scores.csv",index=False)
    comparisons=[]
    for gap,g in s.groupby("gap"):
        for k in (5,10,20):
            w=g.pivot(index="scene",columns="method",values=f"auc{k}")
            for method in ("spatial_1se","random_1se","spatial_zero","oracle"):
                for base in w:
                    if base==method:continue
                    delta=(w[method]-w[base]).to_numpy()
                    ix=np.random.default_rng(248).integers(len(w),size=(5000,len(w)))
                    ci=np.quantile(delta[ix].mean(1),[.025,.975]) if len(w)>1 else (np.nan,np.nan)
                    comparisons.append(dict(gap=gap,threshold=k,method=method,baseline=base,auc=w[method].mean(),
                      base=w[base].mean(),gain=delta.mean(),lo=ci[0],hi=ci[1],wins=int((delta>0).sum()),recordings=len(w)))
    pd.DataFrame(comparisons).to_csv(out/"contrasts.csv",index=False)
    d.groupby(["gap","method"])[["cv_ms","pipeline_ms"]].median().to_csv(out/"timing.csv")
    wide=s.groupby(["gap","method"]).auc5.mean().unstack()
    fig,ax=plt.subplots(figsize=(6.6,3.6),layout="constrained")
    wide[["central","physical","spatial_1se","random_1se","oracle"]].plot(marker="o",ax=ax)
    ax.set(xlabel="Frame gap",ylabel="Pose AUC@5°",ylim=(0,1),xticks=wide.index)
    ax.legend(fontsize=8,ncol=2)
    fig.savefig(out/"selection.png",dpi=160)
    print(wide.round(3).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=["office","tum","bonn"],required=True)
    p.add_argument("--scenes",nargs="+",required=True)
    p.add_argument("--root",type=Path,default=Path("outputs"))
    p.add_argument("--output",type=Path,required=True)
    report(p.parse_args())
