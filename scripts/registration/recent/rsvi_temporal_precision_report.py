"""Matched raw/restored geometry, full-pair accuracy, and separately replayed latency."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc
from rsvi_two_frame_report import IDS

ACCURACY = {"restored_affine_lm","restored_7ac","restored_7ac_central_identity","restored_7ac_central_cov",
            "restored_7ac_angular_cov","raw_5pt_angular_cov"}
RAW = {"central_cov":"raw_7ac_central_cov","angular_cov":"raw_7ac_angular_cov",
       "7ac_affine_lm":"raw_affine_lm","prior_angular":"raw_7ac_angular_identity_prior"}
COST = ["decode_restore_ms","match_ms","initial_ms","fit_ms","wall_ms"]


def collect(root, reference, stage):
    timing = stage=="timing"
    cfg = json.loads((root/"config.json").read_text())
    rows, checks = [], []
    ids = reference[IDS+["gpu"]].drop_duplicates().set_index(["sequence","stride","pair"]).sort_index()
    assert ids.index.is_unique
    raw_modes={"raw_7ac_central_cov","raw_7ac_angular_cov","raw_5pt_angular_cov"}
    expected = set(cfg["timed"]) if timing else (raw_modes if stage=="raw" else ACCURACY)
    seqs = range(6,11) if timing else range(3,11)
    indices = range(0,100,10) if timing else range(100)
    for seq in seqs:
        for gap in (10,20):
            folder = root/f"seq{seq}/cam1/stride{gap}"
            assert int((folder/"complete").read_text()) == len(indices)
            if stage=="raw":
                archive=json.loads((folder/"source.json").read_text())
                assert len(archive["pairs"])==100
            for i in indices:
                v = json.loads((folder/f"{i:03d}.json").read_text())
                assert (v["seq"],v["gap"],v["i"]) == (seq,gap,i)
                stamps = [int(t.split("_")[1]) for t in v["ids"]]
                ref = ids.loc[seq,gap,i]
                assert stamps == [ref.source_ns,ref.target_ns]
                assert len(v["rows"]) == len(expected) and {r["method"] for r in v["rows"]} == expected
                for r in v["rows"]:
                    rows.append(dict(zip(IDS,(seq,"cam1",gap,i,*stamps),strict=True),
                                     **dict(r,model=json.dumps(r["model"])),angle=max(r["rotation"],r["translation_axis"]),
                                     gpu=cfg["gpu"]))
                if stage=="raw":
                    assert v["ids"]==archive["pairs"][i] and v["original_gpu"]==archive["gpu"]==ref.gpu
                    checks.append(dict(sequence=seq,stride=gap,pair=i,original_gpu=ref.gpu,replay_gpu=cfg["gpu"],
                                       **{k:v[k] for k in ("exact_coordinates","exact_affines","exact_precision")}))
                elif stage=="restored":
                    checks.append(dict(sequence=seq,stride=gap,pair=i,source=v["mae_difference"][0],target=v["mae_difference"][1]))
    return pd.DataFrame(rows),pd.DataFrame(checks),cfg


def report(args):
    reference = pd.read_csv("results/rsvi_covariance_confirm/pairs.csv.gz", usecols=IDS+
                            ["gpu","method","valid","rotation","translation_axis","angle","model","truth_available"])
    reference = reference[reference.camera.eq("cam1") & reference.method.isin(RAW)].copy()
    assert reference.truth_available.all() and not reference.duplicated(IDS+["method"]).any()
    reference["method"] = reference.method.map(RAW)
    devices = reference[IDS+["gpu"]].drop_duplicates()
    assert len(devices)==1600 and not devices.duplicated(IDS).any()
    new, checks, cfg = collect(args.root,reference,"restored")
    same, replay, raw_cfg = collect(args.raw,reference,"raw")
    for k in ("solver","gpu","torch","opencv"):
        assert cfg[k]==raw_cfg[k]
    assert cfg["precise"]==raw_cfg["weights"] and cfg["code"]==raw_cfg["comparison"]
    new=new.merge(devices.rename(columns={"gpu":"input_gpu"}),on=IDS,validate="many_to_one")
    raw=new.method.eq("raw_5pt_angular_cov")
    new.loc[raw,"gpu"]=new.loc[raw,"input_gpu"]
    new.loc[raw,"method"]="archived_"+new.loc[raw,"method"]
    reference["method"]="archived_"+reference.method
    new=new.drop(columns="input_gpu")
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    d = pd.concat([reference.drop(columns="truth_available"),new,same],ignore_index=True)
    assert not d.duplicated(IDS+["method"]).any() and d.groupby("method").size().eq(1600).all() and np.isfinite(d.angle).all()
    assert set(d[~d.method.str.startswith("archived_")].gpu)=={cfg["gpu"]}
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    checks.to_csv(out/"restore_replay.csv",index=False)
    replay.to_csv(out/"raw_replay_pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    replay.groupby(["original_gpu","replay_gpu"]).agg(pairs=("pair","size"),
        coordinates=("exact_coordinates","sum"),affines=("exact_affines","sum"),
        precision=("exact_precision","sum")).to_csv(out/"raw_replay_devices.csv")
    configs = {"accuracy":cfg,"same_device_raw":raw_cfg}
    scores=[]
    for (seq,gap,method),g in d.groupby(["sequence","stride","method"]):
        assert len(g)==100
        scores.append(dict(sequence=seq,stride=gap,method=method,failures=int((~g.valid).sum()),
                           rot_median=g.rotation.median(),axis_median=g.translation_axis.median(),
                           **{f"auc{k}":auc(g.angle,k) for k in (5,10,20)}))
    s=pd.DataFrame(scores)
    s.to_csv(out/"recording_stride.csv",index=False)
    summary=s.groupby("method")[["auc5","auc10","auc20"]].mean()
    summary.to_csv(out/"summary.csv")
    contrasts=[]
    for k in (5,10,20):
        wide=s.groupby(["sequence","method"])[f"auc{k}"].mean().unstack()
        draws=np.random.default_rng(248).integers(8,size=(5000,8))
        for name in ("raw_7ac_angular_cov","restored_7ac_angular_cov","raw_5pt_angular_cov","restored_7ac_central_cov"):
            for ref in wide:
                if ref==name:continue
                delta=(wide[name]-wide[ref]).to_numpy()
                lo,hi=np.quantile(delta[draws].mean(1),[.025,.975])
                contrasts.append(dict(threshold=k,method=name,baseline=ref,gain=delta.mean(),lo=lo,hi=hi,wins=int((delta>0).sum())))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    if args.timing is not None:
        timed,_,timing_cfg=collect(args.timing,reference,"timing")
        configs["timing"]=timing_cfg
        assert cfg==timing_cfg
        assert timed.groupby("method").size().eq(100).all()
        assert np.isfinite(timed[COST]).all().all()
        np.testing.assert_allclose(timed[COST[:-1]].sum(axis=1),timed.wall_ms,atol=1e-7)
        timed.to_csv(out/"deployment_pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
        timed.groupby(["gpu","method"])[COST].quantile([.5,.9]).rename_axis(["gpu","method","quantile"]).to_csv(out/"deployment_ms.csv")
        timed.groupby(["sequence","method"]).exact_coordinates.agg(["size","sum"]).to_csv(out/"coordinate_replay.csv")
        timed.groupby(["sequence","stride","method"]).angle.agg(lambda a:auc(a,5)).groupby("method").mean().to_csv(out/"deployment_auc5.csv")
    (out/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    main=["raw_7ac_central_cov","raw_7ac_angular_cov","raw_5pt_angular_cov","restored_7ac_central_cov","restored_7ac_angular_cov"]
    colors=["#696b70","#1b7772","#5084b0","#c17937","#954749"]
    w=s.groupby(["sequence","method"]).auc5.mean().unstack()
    for name,color in zip(main,colors,strict=True):
        axes[0].plot(w.index,100*w[name],marker="o",ms=3,color=color,label=name.replace("_"," "))
    axes[0].set(ylabel="Pose AUC@5° (%)",xlabel="TUM recording",xticks=w.index)
    axes[0].legend(fontsize=6.5)
    axes[1].bar(w.index,100*(w.raw_7ac_angular_cov-w.restored_7ac_central_cov),color="#1b7772")
    axes[1].axhline(0,color="black",lw=.8)
    axes[1].set(ylabel="Raw angular minus restored central (points)",xticks=w.index,xlabel="TUM recording")
    fig.savefig(out/"restoration.png",dpi=165)
    print(summary.round(4))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs/rsvi-dfrsc-precision"))
    p.add_argument("--timing",type=Path)
    p.add_argument("--raw",type=Path,default=Path("outputs/rsvi-temporal-raw"))
    p.add_argument("--output",type=Path,default=Path("results/rsvi_temporal_precision"))
    report(p.parse_args())
