"""Compare strict/loose pose AUC across independent recording populations."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def add(rows, name, frame, scene, gap, parent, label, subset, remarks, input_file, unit="recording", recordings=None):
    assert all(np.isfinite(frame[["auc5","auc10","auc20"]]).all())
    frame=frame[frame.method.isin((parent,label))]
    full=frame[frame.method==parent].sort_values([scene,gap])
    estimate=frame[frame.method==label].sort_values([scene,gap])
    pd.testing.assert_frame_equal(full[[scene,gap]].reset_index(drop=True),estimate[[scene,gap]].reset_index(drop=True))
    assert len(full)==len(estimate)>0
    weights=full[scene].nunique()
    counts=full["scored"] if "scored" in full else full.pairs
    if "scored" in full:np.testing.assert_array_equal(counts,estimate.scored)
    for k in (5,10,20):
        pivot=frame.groupby([scene,"method"])[f"auc{k}"].mean().unstack()
        d=(pivot[label]-pivot[parent]).to_numpy()
        ix=np.random.default_rng(248).integers(weights,size=(5000,weights))
        ci=np.quantile(d[ix].mean(1),[.025,.975]) if weights>2 else np.array([d.min(),d.max()])
        rows.append(dict(dataset=name,selection=subset,baseline=parent,candidate=label,threshold=k,
                         recordings=weights if recordings is None else recordings,statistical_unit=unit,units=weights,
                         interval="paired bootstrap 95%" if weights>2 else "range of traversal gains",
                         selected_pairs=int(full.selected.sum() if "selected" in full else full.pairs.sum()),scored_pairs=int(counts.sum()),
                         auc_parent=pivot[parent].mean(),auc_candidate=pivot[label].mean(),gain=d.mean(),lo=ci[0],hi=ci[1],
                         wins=int((d>0).sum()),comment=remarks,source=str(input_file)))


def report(a):
    rows=[]
    def read(path):
        p=a.root/path/"scores.csv"
        return p,pd.read_csv(p)
    for report,tag in (("rsvi_romav2_confirm","RoMa v2"),("rsvi_two_frame_confirm","RoMa"),("rsvi_affineloma_confirm","AffineLoMa-B")):
        f,s=read(report)
        add(rows,"TUM-RSVI",s[s.camera=="cam1"],"sequence","stride","7ac_affine_lm","physical",tag,
            "Handheld, 500-match cap, strides 10/20",f)
    f,s=read("bonn_rs_dynamic_dense")
    add(rows,"Bonn Dynamic",s,"sequence" if "sequence" in s else "scene","stride","7ac_affine_lm","physical",
        "RoMa v2","24 dynamic recordings, strides 10/20",f)
    f=a.root/"rsvi_covariance_confirm/recording_stride.csv"
    s=pd.read_csv(f).assign(selected=100)
    for cam,label in (("cam1","rolling monochrome"),("cam0","global monochrome")):
        add(rows,"TUM-RSVI",s[s.camera==cam],"sequence","stride","central_cov","angular_cov",cam+" weighted",
            "RoMa v2 precise, "+label+", same 7-AC start",f)
    f=a.root/"bonn_sparse_transfer/recording_stride.csv"
    counts=pd.read_csv(f.parent/"pairs.csv.gz",usecols=["split","sequence","stride","pair","method"])
    counts=counts.query("split=='dynamic'").groupby(["sequence","stride","method"]).pair.nunique().rename("pairs")
    s=pd.read_csv(f).query("split=='dynamic'").join(counts,on=["sequence","stride","method"],validate="one_to_one")
    for parent in ("sparse/physical","sparse/pose_only","dense/physical"):
        add(rows,"Bonn Dynamic",s,"sequence","stride",parent,"ensemble_both","sparse student",
            "Three frozen TUM seeds, same sparse initializer as the two sparse controls",f)
    f=a.root/"penncosyvio_gyro/recordings.csv"
    s=pd.read_csv(f).query("gap==15 and shift==0 and band=='all' and sequence in ['bs','bf']")
    for sensor,g in s.groupby("sensor"):
        for parent,method in (("central_cov","angular_cov"),("central_cov","gyro_calibrated_axis"),("angular_cov","gyro_calibrated_axis")):
            add(rows,"PennCOSYVIO",g,"sequence","gap",parent,method,sensor+" gap 15",
                "B slow/fast traversals, nominal label clock. Gyro branch includes measured IMU and A calibration",f,unit="traversal")
    f=a.root/"hot3d_transfer/recordings.csv"
    s=pd.read_csv(f).query("gap==5 and support=='all_positive'")
    for stream,g in s.groupby("stream"):
        by=g.groupby(["participant","gap","method"]).agg(auc5=("auc5","mean"),auc10=("auc10","mean"),auc20=("auc20","mean"),
                selected=("selected","sum"),scored=("scored","sum")).reset_index()
        for method in ("sensor_rows","sensor_columns"):
            add(rows,"HOT3D",by,"participant","gap","central",method,("RGB" if stream=="214-1" else "global mono")+" gap 5",
                "Mean within each clip, then mean across clips per participant; SLAM reference",f,unit="participant",recordings=g.sequence.nunique())
    f,s=read("openloris_planar_confirm")
    s=s[(s.reference=="nominal")&(s.support=="all")]
    for gap,part in s.groupby("gap"):
        for base in ("central_5000","upright_planar_2pt"):
            add(rows,"OpenLORIS office",part,"sequence","gap",base,"effective500",f"gap {gap}",
                "Wheeled, 5,000 matches, row model at effective weight 500",f)
        for base in ("upright_planar_2pt","planar_shuffle","central_5000"):
            add(rows,"OpenLORIS office",part,"sequence","gap",base,"planar_yaw",f"gap {gap}",
                "Wheeled, calibrated planar base and two readout yaws, 500 nested matches",f)
    out=a.output
    out.mkdir(exist_ok=True,parents=True)
    d=pd.DataFrame(rows)
    d.to_csv(out/"external.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,5.3),width_ratios=[1.22,1],layout="constrained")
    view=d[(d.threshold==5)&(((d.dataset=="TUM-RSVI") & (d.baseline=="central_cov")) |
        ((d.dataset=="Bonn Dynamic") & (d.baseline=="sparse/pose_only")) |
        ((d.dataset=="PennCOSYVIO") & (d.baseline=="central_cov")) |
        ((d.dataset=="HOT3D") & (d.candidate=="sensor_rows")) |
        ((d.dataset=="OpenLORIS office") & (d.baseline=="central_5000") & (d.candidate=="effective500")))].copy()
    y=np.arange(len(view))
    axes[0].errorbar(100*view.gain,y,xerr=100*np.stack((view.gain-view.lo,view.hi-view.gain)),
                     fmt="o",capsize=3,color="#226e82")
    axes[0].axvline(0,color="0.5",lw=.9)
    labels=view.dataset+" · "+view.selection
    labels.loc[view.dataset=="PennCOSYVIO"]+=" · "+view.loc[view.dataset=="PennCOSYVIO","candidate"].map({"angular_cov":"visual","gyro_calibrated_axis":"gyro"})
    axes[0].set(yticks=y,yticklabels=labels,xlabel="Change from central fit in AUC@5° (points)")
    axes[0].set_title("Paired 95% intervals; observed range for Penn (2 traversals)",fontsize=9)
    axes[0].invert_yaxis()
    office=s.groupby(["gap","method"]).auc5.mean().unstack()
    office[["central_5000","effective500","upright_planar_2pt","planar_yaw"]].rename(columns={
        "central_5000":"Central fit","effective500":"Row-aware fit","upright_planar_2pt":"Upright planar",
        "planar_yaw":"Planar with readout yaw"}).plot(ax=axes[1],marker="o")
    axes[1].set(xticks=office.index,xlabel="OpenLORIS color frame gap",ylabel="AUC@5°",ylim=(0,.5))
    axes[1].legend(fontsize=8)
    fig.savefig(out/"external.png",dpi=170)
    print(d[d.threshold==5][["dataset","selection","baseline","auc_parent","auc_candidate","gain","lo","hi"]].round(3).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("results"))
    p.add_argument("--output",type=Path,default=Path("results/rolling_pose_external"))
    report(p.parse_args())
