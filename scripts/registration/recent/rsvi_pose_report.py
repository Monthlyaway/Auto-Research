"""Validate matched support and compute pose AUC on each shutter, stride and reference time."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def auc(x,k):
    errs=np.sort(np.asarray(x),axis=-1)
    if not np.isfinite(errs).all():
        raise ValueError("Undefined AUC input")
    # Release trapezoid integral through successive recalls; extend horizontally
    # to the threshold after the last observation strictly below it.
    n=errs.shape[-1]
    counts=(errs<k).sum(axis=-1)
    e=np.concatenate([np.zeros_like(errs[...,:1]),errs],axis=-1)
    r=(np.arange(n)+.5)/n
    area=(np.diff(e,axis=-1)*r*(errs<k)).sum(axis=-1)
    last=np.take_along_axis(e,np.expand_dims(counts,-1),axis=-1)[...,0]
    return (area+(k-last)*counts/n)/k


def collect(a):
    allrows=[]
    configs={}
    prefix="rsvi" if a.matcher=="roma" else "rsvi-loma"
    for seq in a.sequences:
        for cam in ["cam0","cam1"]:
            for step in [10,20]:
                tag=f"seq{seq}/{cam}/stride{step}"
                folder=a.root/(prefix+"-solver")/tag/a.scoring
                cfg=json.loads((folder/"config.json").read_text())
                configs[tag]=cfg
                expected=cfg["extractor"]["pairs"]
                assert len(expected)==100
                counts={}
                for method in ["gs_5pt","ac_rs_7direct","dai_20pt","dai_44pt"]:
                    for i,ids in enumerate(expected):
                        v=json.loads((folder/f"{i:03d}-{method}.json").read_text())
                        row={k:v[k] for k in ["sequence","camera","stride","pair","source_ns","target_ns",
                                               "method","n_inliers","valid","solver_ms","n_acs","match_ms","gpu"]}
                        assert ids==[f"seq{seq}_{v[k]}" for k in ["source_ns","target_ns"]]
                        assert (v["sequence"],v["camera"],v["stride"],v["pair"],v["method"])==(seq,cam,step,i,method)
                        assert counts.setdefault(i,row["n_acs"])==row["n_acs"]
                        for key in ["release","physical"]:
                            tr=v[key+"_time"]
                            row[key+"_truth_available"]=tr is not None
                            row[key+"_rotation"]=tr["rotation"] if tr else np.nan
                            row[key+"_translation_axis"]=tr["translation_axis"] if tr else np.nan
                        model=v["model"]
                        row["pose"]=json.dumps(model) if model is not None else ""
                        row["zero_velocity"]=bool(np.all(np.asarray(model)[4:]==0)) if model is not None and len(model)>4 else None
                        allrows.append(row)
                if a.scoring=="MSAC":
                    gd=a.root/(prefix+"-gyro")/tag
                    configs[tag+"/gyro"]=json.loads((gd/"config.json").read_text())
                    for i,ids in enumerate(expected):
                        g=pd.read_csv(gd/f"{i:03d}.csv")
                        assert len(g)==(3 if cam=="cam0" else 5) and g.method.is_unique
                        for k,endpoint in zip(["source_ns","target_ns"],ids):
                            assert (g[k]==int(endpoint.split("_")[1])).all()
                        g["solver_ms"]=g.prep_ms+g.solve_ms
                        g["n_acs"]=counts[i]
                        g["gpu"]=cfg["extractor"]["gpu"]
                        allrows.extend(g.to_dict("records"))
    return pd.DataFrame(allrows), configs


def report(a):
    d,cfg=collect(a)
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    allstats,contrasts=[],[]
    rng=np.random.default_rng(314)
    for (seq,cam,step),data in d.groupby(["sequence","camera","stride"]):
        for time in ["physical","release"]:
            avail=data.groupby("pair")[time+"_truth_available"]
            assert avail.nunique().eq(1).all()
            keep=data[data[time+"_truth_available"]].copy()
            keep["angle"]=keep[[time+"_rotation",time+"_translation_axis"]].max(axis=1)
            assert keep.angle.notna().all()
            wide=keep.pivot(index="pair",columns="method",values="angle").sort_index()
            assert wide.notna().all().all()
            n=len(wide)
            starts=rng.integers(n,size=(2000,(n+11)//12))
            ix=((starts[:,:,None]+np.arange(12))%n).reshape(len(starts),-1)[:,:n]
            for name,g in keep.groupby("method"):
                x=wide[name].values
                stats=dict(sequence=seq,camera=cam,stride=step,reference=time,method=name,
                           available=n,selected=100,failures=(~g.valid).sum(),
                           rotation_median=g[time+"_rotation"].median(),
                           translation_median=g[time+"_translation_axis"].median(),median_solver_ms=g.solver_ms.median())
                stats.update({f"auc{k}":auc(x,k) for k in [5,10,20]})
                allstats.append(stats)
                bases=["ac_rs_7direct","gs_5pt"]
                if name=="known_rotation_row":
                    bases+=["known_rotation_raw","gs_row"]
                for base in bases:
                    if base==name: continue
                    b=wide[base].values
                    delta=auc(x[ix],5)-auc(b[ix],5)
                    lo,hi=np.quantile(delta,[.025,.975])
                    contrasts.append(dict(sequence=seq,camera=cam,stride=step,reference=time,method=name,
                                          baseline=base,n=n,change=stats["auc5"]-auc(b,5),lo=lo,hi=hi))
    stats=pd.DataFrame(allstats)
    stats.to_csv(out/"scores.csv",index=False)
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"configs.json").write_text(json.dumps(cfg,indent=2)+"\n")
    if a.matcher=="roma" and (a.root/"rsvi-reference-cli/pairs.csv").is_file() and 1 in a.sequences and a.scoring=="MSAC":
        ref=pd.read_csv(a.root/"rsvi-reference-cli/pairs.csv")
        b=d.query('sequence==1 and camera=="cam0" and stride==10').merge(ref,left_on=["pair","method"],right_on=["pair_id","method"],validate="one_to_one")
        if len(b)!=400: raise ValueError("Incomplete reference CLI replay")
        rows=[]
        for name,g in b.groupby("method"):
            err=(g.release_rotation-g.R_err_deg).abs()
            tr=(g.release_translation_axis-g.t_err_deg).abs()
            rows.append(dict(method=name,pairs=len(g),max_rotation_delta=err.max(),max_translation_delta=tr.max(),
                             inlier_mismatches=(g.n_inliers_x!=g.n_inliers_y).sum()))
        pd.DataFrame(rows).to_csv(out/"cli_replay.csv",index=False)
        ref.to_csv(out/"cli_reference.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    names=["gs_5pt","ac_rs_7direct","dai_44pt","gs_row","known_rotation_row"] if a.scoring=="MSAC" else ["gs_5pt","ac_rs_7direct","dai_44pt"]
    s=stats.query("reference=='physical' and camera=='cam1'").pivot(index=["sequence","stride"],columns="method",values="auc5")
    fig,ax=plt.subplots(figsize=(max(6.3,len(s)*.52),3.6),layout="constrained")
    s[names].plot.bar(ax=ax,rot=0)
    ax.set_xticklabels([f"{seq}/{stride}" for seq,stride in s.index],fontsize=8)
    ax.set(ylabel="Rolling camera pose AUC@5°",xlabel="Recording / frame stride",ylim=(0,1))
    ax.legend(fontsize=7,ncol=3)
    fig.savefig(out/"pose.png",dpi=170)
    print(s.round(3).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequences",type=int,nargs="+",required=True)
    p.add_argument("--matcher",choices=["roma","loma"],default="roma")
    p.add_argument("--root",type=Path,default=Path("outputs"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--scoring",choices=["MAGSAC","MSAC"],default="MSAC")
    report(p.parse_args())
