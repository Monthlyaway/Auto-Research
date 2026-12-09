"""Compare depth-based and epipolar estimates on exactly the same frozen pairs."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc
from rsvi_two_frame_report import IDS


def report(a):
    rows, configs = [], {}
    for seq in a.sequences:
        for gap in (10,20):
            tag = f"seq{seq}/cam1/stride{gap}"
            folder = a.root/"rsvi-da3-solvers"/tag
            parent = a.root/"rsvi-fit-romav2"/tag
            affine = a.root/"rsvi-romav2-affine-lm"/tag/"MAGSAC"
            cfg = json.loads((folder/"config.json").read_text())
            pcfg = json.loads((parent/"config.json").read_text())
            acfg = json.loads((affine/"config.json").read_text())
            assert cfg["extractor"]["matcher"] == pcfg["extractor"] == acfg["extractor"]
            configs[tag] = dict(geometry=cfg,parent=pcfg,affine=acfg)
            expected = cfg["extractor"]["matcher"]["pairs"]
            assert len(expected)==100==int((folder/"complete").read_text())
            for i,ids in enumerate(expected):
                key = (seq,"cam1",gap,i,*[int(s.split("_")[1]) for s in ids])
                records = json.loads((folder/f"{i:03d}.json").read_text())
                assert len(records)==9
                prev = json.loads((parent/f"{i:03d}.json").read_text())
                for v in prev:
                    if v["method"] not in ("physical","pose_only"):
                        continue
                    records.append(dict(v, method="7ac_"+v["method"], initial_ms=v["initial_solver_ms"],
                                   fit_ms=v["ms"], pipeline_ms=v["initial_solver_ms"]+v["ms"]+v["match_ms"]))
                v = json.loads((affine/f"{i:03d}-ac_rs_7direct.json").read_text())
                gt = v["physical_time"]
                records.append(dict(v,method="7ac_affine_lm",truth_available=gt is not None,match_gpu=v["gpu"],
                               rotation=gt["rotation"] if gt else 180.,translation_axis=gt["translation_axis"] if gt else 180.,
                               initial_ms=0.,fit_ms=v["solver_ms"],pipeline_ms=v["match_ms"]+v["solver_ms"]))
                assert len({r["method"] for r in records})==12 and len({r["truth_available"] for r in records})==1
                for r in records:
                    assert tuple(r[k] for k in IDS)==key
                    for col in ("omega","model","shifts","physical_time","release_time"):
                        if col in r: r[col]=json.dumps(r[col])
                rows.extend(records)
    d = pd.DataFrame(rows)
    d["angle"] = d[["rotation","translation_axis"]].max(axis=1)
    assert np.isfinite(d[["rotation","translation_axis"]]).all().all()
    out = a.output
    out.mkdir(parents=True,exist_ok=True)
    (out/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    scores = []
    for (seq,gap,method), group in d.groupby(["sequence","stride","method"]):
        g = group[group.truth_available]
        assert len(group)==100
        scores.append(dict(sequence=seq,stride=gap,method=method,selected=len(group),scored=len(g),
            failures=int((~g.valid).sum()),median_rot=g.rotation.median(),median_axis=g.translation_axis.median(),
            **{f"auc{k}":auc(g.angle,k) for k in (5,10,20)}))
    s = pd.DataFrame(scores)
    s.to_csv(out/"scores.csv",index=False)
    contrasts = []
    for k in (5,10,20):
        w = s.groupby(["sequence","method"])[f"auc{k}"].mean().unstack()
        for name in w:
            refs = {"7ac_affine_lm","7ac_physical"}
            if name.endswith("_physical") and not name.startswith("7ac"):
                prefix=name.removesuffix("_physical")
                refs.update([prefix+"_direct",prefix+"_pose_only"])
            for ref in sorted(refs-{name}):
                delta = (w[name]-w[ref]).to_numpy()
                ix = np.random.default_rng(248).integers(len(w),size=(5000,len(w)))
                lo,hi = np.quantile(delta[ix].mean(axis=1),[.025,.975]) if len(w)>1 else (np.nan,np.nan)
                contrasts.append(dict(threshold=k,method=name,reference=ref,auc=w[name].mean(),base=w[ref].mean(),
                                     change=delta.mean(),lo=lo,hi=hi,wins=int((delta>0).sum()),recordings=len(w)))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    d.groupby(["method","match_gpu","depth_gpu"],dropna=False)[["match_ms","da3_ms","sample_ms","initial_ms","fit_ms","pipeline_ms"]].median().to_csv(out/"timing.csv")
    d.groupby("method").agg(pairs=("pair","size"),failed=("valid",lambda s:int((~s).sum())),
        depth_valid_median=("depth_valid","median"),depth_valid_min=("depth_valid","min"),inliers=("inliers","median"),
        shift_scale=("scale","median")).to_csv(out/"support.csv")
    fig,ax=plt.subplots(figsize=(7,4.8),layout="constrained")
    w=s.groupby("method").auc5.mean().sort_values()
    w.plot.barh(ax=ax,color=["#23628b" if v.endswith("physical") else "#82929c" for v in w.index])
    ax.set(xlabel="Recording-macro pose AUC@5°",ylabel="",xlim=(0,1))
    fig.savefig(out/"pose.png",dpi=170)
    print(w.round(4).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequences",type=int,nargs="+",required=True)
    p.add_argument("--root",type=Path,default=Path("outputs"))
    p.add_argument("--output",type=Path,required=True)
    report(p.parse_args())
