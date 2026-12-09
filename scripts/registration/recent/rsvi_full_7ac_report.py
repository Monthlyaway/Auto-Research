"""Score binding-default RANSAC and forced released BA on the frozen frame pairs."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from rsvi_pose_report import auc
from rsvi_two_frame_report import IDS


def run(a):
    rows,configs=[],{}
    for seq in a.sequences:
        for gap in (10,20):
            tag=f"seq{seq}/cam1/stride{gap}"
            folder=a.root/"rsvi-full-7ac"/tag
            assert (folder/"complete").read_text().strip()=="100"
            cfg=json.loads((folder/"config.json").read_text())
            configs[tag]=cfg
            for i,ids in enumerate(cfg["parent"]["extractor"]["pairs"]):
                orig=json.loads((a.root/"rsvi-roma-affine-lm"/tag/"MAGSAC"/f"{i:03d}-ac_rs_7direct.json").read_text())
                expanded=json.loads((folder/f"{i:03d}.json").read_text())
                assert tuple(orig[k] for k in IDS)==tuple(expanded[k] for k in IDS)==(seq,"cam1",gap,i,*[int(s.split("_")[1]) for s in ids])
                views=json.loads((a.root/"rsvi-fit-bearings"/tag/f"{i:03d}.json").read_text())
                records=expanded["rows"]
                main,extra=records
                main["cost"]=main["ms"]
                extra["cost"]=main["ms"]+extra["ms"]
                records.append(dict(method="example_budget_affine_lm",model=orig["model"],valid=orig["valid"],
                                    ms=orig["solver_ms"],cost=orig["solver_ms"],center=orig["physical_time"],nominal=orig["release_time"]))
                for r in views:
                    if r["method"] not in ("physical","pose_only"): continue
                    assert tuple(r[k] for k in IDS)==tuple(orig[k] for k in IDS)
                    records.append(dict(r,center=dict(rotation=r["rotation"],translation_axis=r["translation_axis"]) if r["truth_available"] else None,
                                    nominal=None,cost=r["ms"]+r["initial_solver_ms"]))
                for r in records:
                    for name in ("nominal","center"):
                        t=r[name]
                        if t is None:continue
                        model=r["model"]
                        zero=None if model is None or len(model)!=8 else bool(np.all(np.array(model)[4:]==0))
                        rows.append(dict(**{k:orig[k] for k in IDS},method=r["method"],clock=name,**{k:t[k] for k in ("rotation","translation_axis")},
                                    valid=r["valid"],zero_rs=zero,model=json.dumps(model),match_ms=orig["match_ms"],match_gpu=orig["gpu"],
                                    step_ms=r["ms"],pipeline_ms=r["cost"]+orig["match_ms"],iterations=expanded["iterations"] if r in (main,extra) else None,
                                    inliers=len(expanded["inliers"]) if r in (main,extra) else orig["n_inliers"] if r["method"]=="example_budget_affine_lm" else None))
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    d=pd.DataFrame(rows)
    d["angle"]=d[["rotation","translation_axis"]].max(axis=1)
    assert np.isfinite(d.angle).all()
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    scores=[]
    for (seq,gap,clock,name),g in d.groupby(["sequence","stride","clock","method"]):
        assert len(g)==100
        scores.append(dict(sequence=seq,stride=gap,clock=clock,method=name,scored=len(g),failed=int((~g.valid).sum()),
                        zero_rs=g.zero_rs.mean(),median_rot=g.rotation.median(),median_axis=g.translation_axis.median(),
                        **{f"auc{k}":auc(g.angle,k) for k in (5,10,20)}))
    s=pd.DataFrame(scores)
    s.to_csv(out/"scores.csv",index=False)
    contrasts=[]
    for clock,group in s.groupby("clock"):
        for k in (5,10,20):
            w=group.groupby(["sequence","method"])[f"auc{k}"].mean().unstack()
            for name in w:
                for base in ("binding_defaults","example_budget_affine_lm","direct_affine_lm"):
                    if name==base:continue
                    delta=(w[name]-w[base]).to_numpy()
                    ix=np.random.default_rng(248).integers(len(w),size=(5000,len(w)))
                    ci=np.quantile(delta[ix].mean(axis=1),[.025,.975]) if len(w)>1 else (np.nan,np.nan)
                    contrasts.append(dict(method=name,baseline=base,clock=clock,threshold=k,auc=w[name].mean(),base=w[base].mean(),
                                    gain=delta.mean(),lo=ci[0],hi=ci[1],wins=int((delta>0).sum()),recordings=len(w)))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    d.query("clock=='center'").groupby(["method","match_gpu"])[["match_ms","step_ms","pipeline_ms","inliers","iterations"]].median().to_csv(out/"timing.csv")
    print(s.query("clock=='center'").groupby("method")[["auc5","auc10","auc20","zero_rs"]].mean().round(4).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequences",type=int,nargs="+",required=True)
    p.add_argument("--root",type=Path,default=Path("outputs"))
    p.add_argument("--output",type=Path,required=True)
    run(p.parse_args())
