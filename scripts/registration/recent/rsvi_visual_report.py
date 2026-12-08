"""Compare RGB-only neighboring-view corrections to matched two-view and inertial solvers."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rsvi_pose_report import auc

KEYS=["sequence","camera","stride","pair","source_ns","target_ns"]


def report(a):
    prefix="rsvi" if a.matcher=="roma" else "rsvi-loma"
    records=[]
    cfg={}
    for seq in a.sequences:
        for cam in ["cam0","cam1"]:
            for step in [10,20]:
                tag=f"seq{seq}/{cam}/stride{step}"
                root=a.root/(prefix+"-visual")/tag
                cfg[tag]=json.loads((root/"config.json").read_text())
                vis=pd.concat(pd.read_csv(root/f"{i:03d}.csv") for i in range(100))
                assert set(vis.method)==({"neighbors","image_velocity","two_frame","reverse"} if cam=="cam1" else {"neighbors"})
                vis["ms"]=vis.added_ms+vis.final_ms
                vr=vis.query("method=='neighbors'").set_index(KEYS).sort_index()
                methods=[(m,a.root/(prefix+"-solver")/tag/"MSAC",m) for m in ["gs_5pt","ac_rs_7direct","dai_44pt"]]
                if a.affine_lm:
                    lm=a.affine_lm/tag/"MAGSAC"
                    cfg[tag+"/affine_lm"]=json.loads((lm/"config.json").read_text())
                    assert cfg[tag+"/affine_lm"]["extractor"]==cfg[tag]["extractor"]
                    methods.append(("affine_lm_magsac",lm,"ac_rs_7direct"))
                for method,folder,source_method in methods:
                    rows=[]
                    for i in range(100):
                        raw=json.loads((folder/f"{i:03d}-{source_method}.json").read_text())
                        tr=raw["physical_time"]
                        rows.append({**{k:raw[k] for k in KEYS},**dict(method=method,valid=raw["valid"],ms=raw["solver_ms"],
                                     n_acs=raw["n_acs"],match_ms=raw["match_ms"],gpu=raw["gpu"],
                                     rotation=tr["rotation"] if tr else np.nan,translation_axis=tr["translation_axis"] if tr else np.nan,
                                     truth_available=tr is not None,unique_images=2)})
                    data=pd.DataFrame(rows).set_index(KEYS).sort_index()
                    assert data.index.equals(vr.index) and data.truth_available.equals(vr.truth_available)
                    if cam=="cam0" and method=="gs_5pt":
                        np.testing.assert_allclose(vr[["rotation","translation_axis"]],data[["rotation","translation_axis"]],atol=2e-5,rtol=0)
                    if method=="gs_5pt":
                        anchor=data[["n_acs","match_ms","gpu"]]
                    else:
                        pd.testing.assert_frame_equal(data[anchor.columns],anchor)
                    records.append(data.reset_index())
                if a.dfrsc and cam=="cam1":
                    restored=a.root/"rsvi-dfrsc-solver"/tag/"MSAC"
                    cfg[tag+"/dfrsc"]=json.loads((restored/"config.json").read_text())
                    assert cfg[tag+"/dfrsc"]["extractor"]["pairs"]==cfg[tag]["extractor"]["pairs"]
                    for solver in ["gs_5pt","ac_rs_7direct","dai_20pt","dai_44pt"]:
                        rows=[]
                        for i in range(100):
                            value=json.loads((restored/f"{i:03d}-{solver}.json").read_text())
                            gt=value["physical_time"]
                            key=tuple(value[k] for k in KEYS)
                            rows.append(dict(**{k:value[k] for k in KEYS},method="dfrsc_"+solver,
                                unique_images=vr.loc[key,"unique_images"],valid=value["valid"],ms=value["solver_ms"],
                                n_acs=value["n_acs"],match_ms=value["match_ms"],gpu=value["gpu"],
                                truth_available=gt is not None,rotation=gt["rotation"] if gt else np.nan,
                                translation_axis=gt["translation_axis"] if gt else np.nan))
                        parsed=pd.DataFrame(rows).set_index(KEYS).sort_index()
                        assert parsed.index.equals(vr.index) and parsed.truth_available.equals(vr.truth_available)
                        records.append(parsed.reset_index())
                gy=pd.concat(pd.read_csv(a.root/(prefix+"-gyro")/tag/f"{i:03d}.csv") for i in range(100))
                gy=gy.query("method=='known_rotation_row'").rename(columns={"physical_rotation":"rotation",
                    "physical_translation_axis":"translation_axis","physical_truth_available":"truth_available"})
                gy["ms"]=gy.prep_ms+gy.solve_ms
                gy["unique_images"]=2
                assert gy.set_index(KEYS).sort_index().index.equals(vr.index)
                for group in [vis,gy]:
                    records.append(group.merge(anchor.reset_index(),on=KEYS,validate="many_to_one"))

    d=pd.concat(records,ignore_index=True)
    d=d.drop(columns=[k for k in ["release_rotation","release_translation_axis","release_truth_available"] if k in d])
    d["pose_angle"]=d[["rotation","translation_axis"]].max(axis=1)
    results,comparisons=[],[]
    rng=np.random.default_rng(33)
    for (seq,cam,step),g in d.groupby(["sequence","camera","stride"]):
        wide=g.query("truth_available").pivot(index="pair",columns="method",values="pose_angle").sort_index()
        assert g.groupby("method").size().eq(100).all() and wide.notna().all().all()
        n=len(wide)
        starts=rng.integers(n,size=(2000,(n+11)//12))
        ix=((starts[:,:,None]+np.arange(12))%n).reshape(len(starts),-1)[:,:n]
        for m,v in g.groupby("method"):
            x=wide[m].values
            results.append(dict(sequence=seq,camera=cam,stride=step,method=m,n=n,auc5=auc(x,5),
                                auc10=auc(x,10),auc20=auc(x,20),median_ms=v.ms.median(),
                                failures=(~v.valid).sum(),fallbacks=v.local_fallback.eq(True).sum(),
                                rotation_median=v.rotation.median(),translation_median=v.translation_axis.median()))
            for base in ["ac_rs_7direct","gs_5pt","known_rotation_row"]+(["affine_lm_magsac"] if a.affine_lm else [])+(["dfrsc_gs_5pt"] if a.dfrsc and cam=="cam1" else []):
                if m==base: continue
                y=wide[base].values
                ci=np.quantile(auc(x[ix],5)-auc(y[ix],5),[.025,.975])
                comparisons.append(dict(sequence=seq,camera=cam,stride=step,method=m,baseline=base,
                                        n=n,change=auc(x,5)-auc(y,5),lo=ci[0],hi=ci[1]))
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    s=pd.DataFrame(results)
    s.to_csv(out/"scores.csv",index=False)
    d["total_ms"]=d.ms+d.match_ms
    d.groupby(["gpu","camera","method"]).agg(pairs=("pair","size"),median_extraction_ms=("match_ms","median"),
        median_cpu_ms=("ms","median"),median_total_ms=("total_ms","median"),
        min_matches=("n_acs","min"),median_matches=("n_acs","median")).to_csv(out/"timing.csv")
    aggregate=[]
    effects=[]
    eligible=d.query("truth_available")
    for (cam,method),values in eligible.groupby(["camera","method"]):
        for k in [5,10,20]:
            per_seq=s.query("camera==@cam and method==@method").groupby("sequence")[f"auc{k}"].mean()
            aggregate.append(dict(camera=cam,method=method,threshold=k,sequences=len(per_seq),pairs=len(values),
                                  macro=per_seq.mean(),pooled=auc(values.pose_angle,k)))
            for base in ["gs_5pt","ac_rs_7direct","affine_lm_magsac","dfrsc_gs_5pt"]:
                if base==method: continue
                ref=s.query("camera==@cam and method==@base").groupby("sequence")[f"auc{k}"].mean()
                if ref.empty: continue
                assert per_seq.index.equals(ref.index)
                diff=per_seq-ref
                ci=[np.nan,np.nan]
                if len(diff)>1:
                    idx=np.random.default_rng(336).integers(len(diff),size=(5000,len(diff)))
                    ci=np.quantile(diff.to_numpy()[idx].mean(1),[.025,.975])
                effects.append(dict(camera=cam,method=method,baseline=base,threshold=k,sequences=len(diff),
                                    wins=(diff>0).sum(),change=diff.mean(),lo=ci[0],hi=ci[1]))
    pd.DataFrame(aggregate).to_csv(out/"aggregate.csv",index=False)
    pd.DataFrame(effects).to_csv(out/"recording_contrasts.csv",index=False)
    pd.DataFrame(comparisons).to_csv(out/"contrasts.csv",index=False)
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"configs.json").write_text(json.dumps(cfg,indent=2)+"\n")
    wide=s.query("camera=='cam1'").pivot(index=["sequence","stride"],columns="method",values="auc5")
    fig,ax=plt.subplots(figsize=(max(6,len(wide)*.6),3.6),layout="constrained")
    methods=["ac_rs_7direct","affine_lm_magsac","dfrsc_gs_5pt","two_frame","neighbors","image_velocity","known_rotation_row"]
    wide[[m for m in methods if m in wide]].plot.bar(ax=ax,rot=0)
    ax.set(xlabel="Recording / stride",ylabel="Pose AUC@5°",ylim=(0,1))
    ax.legend(fontsize=7,ncol=3)
    fig.savefig(out/"visual_evidence.png",dpi=170)
    print(wide.round(4).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--matcher",choices=["roma","loma"],default="roma")
    p.add_argument("--affine-lm",type=Path)
    p.add_argument("--dfrsc",action="store_true")
    p.add_argument("--root",type=Path,default=Path("outputs"))
    p.add_argument("--sequences",nargs="+",type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    report(p.parse_args())
