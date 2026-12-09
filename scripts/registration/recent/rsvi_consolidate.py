"""Join the reported pose comparators by complete frame identity and split."""
import argparse
from hashlib import file_digest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc
from rsvi_two_frame_report import IDS

# Match frame identities across pipelines. Restoring RGB or changing the
# matcher can change the correspondences on those same frames.
CASES={
    "rsvi_affineloma_confirm":("AffineLoMa-B",{"7ac_affine_lm":"7-AC affine LM","gs_example":"GS five-point",
        "physical":"Two-image angular fit","permuted":"Permuted rows","pose_only":"Central refit"}),
    "rsvi_two_frame_confirm":("RoMa",{"7ac_affine_lm":"7-AC affine LM","gs_example":"GS five-point",
        "physical":"Two-image angular fit","permuted":"Permuted rows","pose_only":"Central refit","7ac_physical_times":"7-AC physical rows"}),
    "rsvi_gs_init_confirm":("RoMa",{"gs_physical":"Two-image angular fit, five-point start"}),
    "rsvi_dai_confirm":("RoMa",{"dai_20pt":"Dai 20-point","dai_44pt":"Dai 44-point"}),
    "rsvi_full_7ac_confirm":("RoMa",{"binding_defaults":"7-AC full compute","direct_affine_lm":"7-AC forced affine LM"}),
    "rsvi_constant_release_confirm":("RoMa",{"rate_symmetric":"SOFT2-RS motion equation"}),
    "rsvi_dfrsc_confirm":("RoMa",{"dfrsc_ac_rs_7direct":"DFRSC + 7-AC","dfrsc_gs_5pt":"DFRSC + five-point"}),
    "rsvi_romav2_confirm":("RoMa v2",{"7ac_affine_lm":"7-AC affine LM","gs_example":"GS five-point","physical":"Two-image angular fit",
                    "permuted":"Permuted rows","pose_only":"Central refit"}),
    "rsvi_constant_romav2_confirm":("RoMa v2",{"rate_symmetric":"SOFT2-RS motion equation"}),
    "rsvi_covariance_confirm":("RoMa v2",{"angular_cov":"Covariance-weighted angular fit","central_cov":"Covariance-weighted central fit",
        "angular_identity":"Angular fit with row derivatives","angular_trace":"Angular fit with isotropic uncertainty"}),
    "rsvi_da3_confirm":("RoMa v2",{"reposed_shift_direct":"RePoseD scale + shifts","reposed_scale_direct":"RePoseD scale",
                    "da3_physical":"Two-image angular fit, DA3 start","da3_direct":"Direct DA3","reposed_shift_physical":"Two-image angular fit, RePoseD start"}),
}


def read_results(root):
    frames,manifest=[],[]
    for name,(matcher,names) in CASES.items():
        f=root/name/"pairs.csv.gz"
        d=pd.read_csv(f,low_memory=False)
        d=d[d.camera.eq("cam1") & d.method.isin(names)].copy()
        if "clock" in d:d=d.query("clock=='center'").copy()
        if "truth_available" in d: assert d.truth_available.all()
        assert set(d.method)==set(names)
        if name=="rsvi_covariance_confirm":
            d["match_gpu"]=d.gpu
            d["pipeline_ms"]=d.match_ms+d.initial_ms+d.ms
        if "depth_gpu" not in d:d["depth_gpu"]=""
        d["depth_gpu"]=d.depth_gpu.fillna("")
        d["method"]=d.method.map(names)
        d["matcher"]=matcher
        d["rgb_frames"]=np.where(d.method.str.startswith("DFRSC"),6,2)
        # Direct DA3 uses no correspondence input in its timed pipeline.
        direct=d.method.eq("Direct DA3")
        d.loc[direct,"matcher"]="DA3"
        d.loc[direct,"match_gpu"]=""
        d["source_report"]=name
        frames.append(d[[*IDS,"matcher","method","valid","rotation","translation_axis","pipeline_ms","match_gpu","depth_gpu","rgb_frames","source_report"]])
        with f.open("rb") as stream:
            manifest.append(dict(report=name,source=str(f),sha256=file_digest(stream,"sha256").hexdigest()))
    return pd.concat(frames,ignore_index=True),pd.DataFrame(manifest)


def run(a):
    d,manifest=read_results(a.input)
    keys=d[IDS].drop_duplicates().sort_values(IDS).reset_index(drop=True)
    assert len(keys)==1600 and set(keys.sequence)==set(range(3,11))
    for _,g in d.groupby(["matcher","method"]):
        pd.testing.assert_frame_equal(keys,g[IDS].sort_values(IDS).reset_index(drop=True))
    assert np.isfinite(d[["rotation","translation_axis","pipeline_ms"]]).all().all()
    d["angle"]=d[["rotation","translation_axis"]].max(axis=1)
    scores=[]
    for (family,method,seq,gap),g in d.groupby(["matcher","method","sequence","stride"]):
        assert len(g)==100
        scores.append(dict(matcher=family,method=method,sequence=seq,stride=gap,failures=int((~g.valid).sum()),
                     **{f"auc{k}":auc(g.angle,k) for k in (5,10,20)},median_rot=g.rotation.median(),median_axis=g.translation_axis.median()))
    s=pd.DataFrame(scores)
    out=a.output
    out.mkdir(exist_ok=True,parents=True)
    manifest.to_csv(out/"sources.csv",index=False)
    s.to_csv(out/"recording_stride.csv",index=False)
    macro=s.groupby(["matcher","method"]).agg(auc5=("auc5","mean"),auc10=("auc10","mean"),auc20=("auc20","mean"),failures=("failures","sum"))
    cost=d.groupby(["matcher","method","match_gpu","depth_gpu"],dropna=False).pipeline_ms.agg(["size","median"])
    cost.to_csv(out/"timing_by_device.csv")
    original=d[(d.matcher=="RoMa") & (d.method=="Two-image angular fit")]
    restored=d[d.method=="DFRSC + 7-AC"]
    timing=original.merge(restored,on=IDS,validate="one_to_one",suffixes=("_original","_restored"))
    timing=timing[timing.match_gpu_original==timing.match_gpu_restored]
    timing.groupby("match_gpu_original").agg(
        pairs=("pair","size"),angular_ms=("pipeline_ms_original","median"),
        dfrsc_ms=("pipeline_ms_restored","median")).to_csv(out/"same_device_temporal_cost.csv")
    summary=macro.reset_index()
    summary["pairs"]=len(keys)
    summary["recordings"]=keys.sequence.nunique()
    summary["max_rgb_frames"]=np.where(summary.method.str.startswith("DFRSC"),6,2)
    summary.to_csv(out/"main.csv",index=False)
    contrasts=[]
    for k in (5,10,20):
        w=s.groupby(["sequence","matcher","method"])[f"auc{k}"].mean().unstack(["matcher","method"])
        primaries=[(fam,"Two-image angular fit") for fam in ("AffineLoMa-B","RoMa","RoMa v2")]
        primaries.append(("RoMa v2","Covariance-weighted angular fit"))
        for fam,candidate in primaries:
            main=w[fam,candidate]
            for family,name in w:
                if family not in (fam,"DA3") or name==candidate:continue
                delta=(main-w[family,name]).to_numpy()
                idx=np.random.default_rng(248).integers(len(delta),size=(5000,len(delta)))
                ci=np.quantile(delta[idx].mean(axis=1),[.025,.975])
                contrasts.append(dict(matcher=fam,candidate=candidate,reference_matcher=family,reference=name,threshold=k,change=delta.mean(),
                                   lo=ci[0],hi=ci[1],wins=int((delta>0).sum()),recordings=len(delta)))
    pd.DataFrame(contrasts).to_csv(out/"paired_recordings.csv",index=False)
    fig,(one,two)=plt.subplots(1,2,figsize=(11,4.4),width_ratios=[1.12,1],layout="constrained")
    main=macro.reset_index()
    main=main[main.method.isin(["Dai 20-point","7-AC full compute","7-AC affine LM","Central refit","Two-image angular fit","DFRSC + 7-AC","SOFT2-RS motion equation","Covariance-weighted central fit","Covariance-weighted angular fit"])]
    main.pivot(index="method",columns="matcher",values="auc5").plot.barh(ax=one,color=["#8d9698","#527787","#bd652e"],width=.78)
    one.set(xlabel="Pose AUC@5°",ylabel="",xlim=(0,1))
    r=s.query("matcher=='RoMa v2' and method in ['7-AC affine LM','Two-image angular fit','Covariance-weighted central fit','Covariance-weighted angular fit']")
    r.groupby(["sequence","method"]).auc5.mean().unstack().plot(ax=two,marker="o",color=["#777777","#2e718f","#997aaa","#bd652e"])
    two.set(title="RoMa v2 precise",xlabel="TUM-RSVI cam1 recording",ylabel="Pose AUC@5°",ylim=(0,1),xticks=range(3,11))
    two.legend(fontsize=8)
    fig.savefig(out/"rolling_pose.png",dpi=180)
    print(summary[["matcher","method","auc5","auc10","auc20"]].round(3).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,default=Path("results"))
    p.add_argument("--output",type=Path,default=Path("results/rolling_pose_main"))
    run(p.parse_args())
