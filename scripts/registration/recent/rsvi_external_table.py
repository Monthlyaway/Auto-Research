"""Compare strict/loose pose AUC across independent recording populations."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def add(rows, name, frame, scene, gap, parent, label, subset, remarks, input_file):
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
        ci=np.quantile(d[ix].mean(1),[.025,.975])
        rows.append(dict(dataset=name,selection=subset,baseline=parent,candidate=label,threshold=k,recordings=weights,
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
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),width_ratios=[1.18,1],layout="constrained")
    view=d[(d.threshold==5)&(d.baseline!="upright_planar_2pt")&(d.candidate!="planar_yaw")].copy()
    y=np.arange(len(view))
    axes[0].errorbar(100*view.gain,y,xerr=100*np.stack((view.gain-view.lo,view.hi-view.gain)),
                     fmt="o",capsize=3,color="#226e82")
    axes[0].axvline(0,color="0.5",lw=.9)
    axes[0].set(yticks=y,yticklabels=view.dataset+" · "+view.selection,xlabel="Change in AUC@5° (percentage points)")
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
