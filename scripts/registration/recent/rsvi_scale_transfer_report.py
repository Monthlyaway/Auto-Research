"""Score prior transfer with native ScanNet weighting and TUM recording-macro weighting."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc
from scannet_transfer_report import THRESHOLDS, bootstrap_auc, compute_pose_error, pose_auc

METHODS=("start","central","original_075","central_start_075","central_start_010","estimated","start_if_zero")


def flatten(trial, info, truth=None):
    records=trial["rows"]
    assert tuple(r["method"] for r in records)==METHODS
    rows=[]
    stats=trial["selection"]
    for r in records:
        m=r["model"]
        assert bool(stats)==(m is not None)==r["valid"]
        rot,axis=r["rotation"],r["translation_axis"]
        if truth is not None:
            axis,rot=compute_pose_error(np.array(m)[:3],np.array(m)[3],truth[:,:3],truth[:,3]) if m is not None else (90.,90.)
        rows.append(dict(info,method=r["method"],valid=r["valid"],model=json.dumps(m),rotation=rot,translation_axis=axis,
                         angle=max(rot,axis),prior=stats.get("scale"),selection_ms=stats.get("selection_ms"),
                         fit_ms=r["refine_ms"],initial_ms=trial["initial_ms"],match_ms=trial["match_ms"]))
    return rows


def collect(root):
    rows=[]; configs={}
    with np.load("data/scannet1500/test.npz") as data:
        names,poses=data["name"],data["rel_pose"].reshape(-1,3,4)
    sn=root/"scannet"
    assert int((sn/"complete").read_text())==len(names)==1500
    configs["scannet"]=json.loads((sn/"config.json").read_text())
    for d in ("scannet","tum"):
        configs[d+"/prior"]=json.loads((root/d/"prior-config.json").read_text())
    for i,(key,pose) in enumerate(zip(names,poses,strict=True)):
        obj=json.loads((sn/f"{i:04d}.json").read_text())
        assert obj["i"]==i and obj["key"]==key.tolist() and len(obj["trials"])==5
        for j,t in enumerate(obj["trials"]):
            assert t["trial"]==j
            rows.extend(flatten(t,dict(dataset="ScanNet",group=int(key[0]),pair=i,source=int(key[2]),target=int(key[3]),trial=j),pose))
    for seq in range(3,11):
        for cam in ("cam1","cam0"):
            for gap in (10,20):
                tag=f"seq{seq}/{cam}/stride{gap}"
                cell=root/"tum"/tag
                configs[tag]=json.loads((cell/"config.json").read_text())
                assert int((cell/"complete").read_text())==100
                pairs=configs[tag]["extractor"]["pairs"]
                for i,ids in enumerate(pairs):
                    t=json.loads((cell/f"{i:03d}.json").read_text())
                    assert t["ids"]==ids and (t["sequence"],t["camera"],t["stride"],t["pair"])==(seq,cam,gap,i)
                    assert t["truth_available"]
                    rows.extend(flatten(t,dict(dataset=cam,group=seq,pair=i,stride=gap,trial=0,
                                source=int(ids[0].split("_")[1]),target=int(ids[1].split("_")[1]))))
    return pd.DataFrame(rows),configs


def verify(d):
    den=pd.read_csv("results/scannet1500_dense/trials.csv.gz")
    tum=pd.read_csv("results/rsvi_romav2_confirm/pairs.csv.gz")
    for dataset,rows in d.groupby("dataset"):
        if dataset=="ScanNet":
            parent=den.rename(columns={"i":"pair"})
            methods=dict(start="all_native",central="raw_central",original_075="raw_rows")
            ids=["pair","trial"]
        else:
            rows=rows.astype({"stride":"int64"})
            parent=tum[tum.camera==dataset].rename(columns={"source_ns":"source","target_ns":"target","sequence":"group"})
            methods=dict(start="7ac_example",central="pose_only",original_075="physical" if dataset=="cam1" else "false_rolling")
            ids=["group","stride","pair","source","target"]
        for name,ref in methods.items():
            a=rows[rows.method==name].set_index(ids).sort_index()
            b=parent[parent.method==ref].set_index(ids).sort_index()
            pd.testing.assert_index_equal(a.index,b.index)
            np.testing.assert_array_equal(a.valid,b.valid)
            np.testing.assert_allclose(a.angle,b.angle,rtol=0,atol=1e-6)


def report(a):
    d,configs=collect(a.root)
    verify(d)
    out=a.output
    out.mkdir(exist_ok=True,parents=True)
    (out/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    d.to_csv(out/"trials.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    d["pipeline_ms"]=d.match_ms+d.initial_ms+d.fit_ms
    d.groupby(["dataset","method"])[["match_ms","initial_ms","fit_ms","pipeline_ms"]].median().to_csv(out/"stage_ms.csv")
    sel=d[d.method=="estimated"].groupby("dataset")
    sel.prior.agg(scored="size",valid="count",zero=lambda s:s.eq(0.).sum(),median="median",p90=lambda s:s.quantile(.9)).to_csv(out/"selection.csv")
    scores=[]; contrasts=[]; cells=[]
    for dataset,g in d.groupby("dataset"):
        if dataset=="ScanNet":
            num=100
            weights=np.random.default_rng(248).multinomial(num,np.full(num,1/num),size=5000)
        else:
            ids=np.random.default_rng(248).integers(8,size=(5000,8))
        for k in THRESHOLDS:
            boot={}; point={}
            for name,rows in g.groupby("method"):
                if dataset=="ScanNet":
                    assert len(rows)==7500 and rows.group.nunique()==num
                    point[name]=pose_auc(rows.angle.to_numpy(),[k])[0]
                    boot[name]=bootstrap_auc(rows.angle.to_numpy(),rows.group.to_numpy(),weights,k)
                else:
                    series=rows.groupby(["group","stride"]).angle.agg(lambda x:auc(x,k))
                    assert len(series)==16 and len(rows)==1600
                    for (seq,gap),v in series.items():
                        cells.append(dict(dataset=dataset,method=name,sequence=seq,stride=gap,threshold=k,auc=v))
                    rec=series.groupby("group").mean().to_numpy()
                    point[name]=rec.mean()
                    boot[name]=rec[ids].mean(1)
                scores.append(dict(dataset=dataset,threshold=k,method=name,auc=point[name],trials=len(rows),failures=int((~rows.valid).sum())))
            for name in ("estimated","start_if_zero","central_start_010"):
                for ref in METHODS:
                    if ref==name:continue
                    lo,hi=np.quantile(boot[name]-boot[ref],[.025,.975])
                    contrasts.append(dict(dataset=dataset,threshold=k,method=name,baseline=ref,gain=point[name]-point[ref],lo=lo,hi=hi))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    pd.DataFrame(cells).to_csv(out/"recording_stride.csv",index=False)
    s=pd.DataFrame(scores)
    s.to_csv(out/"scores.csv",index=False)
    p=s[s.threshold==5].pivot(index="dataset",columns="method",values="auc")
    fig,ax=plt.subplots(figsize=(8.2,4.1),layout="constrained")
    (100*p[["start","central","original_075","central_start_010","estimated","start_if_zero"]]).rename(
        index={"cam1":"TUM rolling","cam0":"TUM global"},columns={"original_075":"Fixed .075","central_start_010":"Fixed .01",
        "start_if_zero":"Keep start if zero","start":"Initializer","central":"Central","estimated":"Estimated"}).plot.bar(ax=ax,rot=0)
    ax.set(xlabel="",ylabel="Pose AUC@5° (%)")
    ax.legend(fontsize=8,ncol=3)
    fig.savefig(out/"cameras.png",dpi=165)
    print(p.round(4).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs/rsvi-scale-real"))
    p.add_argument("--output",type=Path,default=Path("results/rsvi_readout_scale_real"))
    report(p.parse_args())
