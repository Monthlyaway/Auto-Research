"""Compare the released sparse refiner with the fixed sparse and dense pose pipelines."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc
from rsvi_two_frame_report import IDS


def read(path):
    return json.loads(path.read_text())


def collect(a):
    rows, configs = [], {}
    for seq in a.sequences:
        for gap in (10,20):
            tag = f"seq{seq}/cam1/stride{gap}"
            src = a.root/"rsvi-patch2pix-pose"/tag
            assert int((src/"complete").read_text()) == 100
            cfg = read(src/"config.json")
            configs[tag] = cfg
            sparse = cfg["matcher"]["extractor"]
            assert sparse == read(a.root/"rsvi-fit-loma"/tag/"config.json")["extractor"]
            for i, ids in enumerate(sparse["pairs"]):
                dg = f"{i:03d}.json"
                key = [seq,"cam1",gap,i,*[int(v.partition("_")[2]) for v in ids]]
                vals = read(src/dg)
                assert {v["method"] for v in vals} == {"p2p_joint","p2p_confident","p2p_transport"}
                for family in ["loma","romav2"]:
                    row, = [v for v in read(a.root/("rsvi-fit-"+family)/tag/dg) if v["method"]=="physical"]
                    vals.append(dict(row,method=family+"_physical",fit_ms=row["ms"],feature_ms=0.,refiner_gpu=""))
                row = read(a.root/"rsvi-loma-affine-lm"/tag/"MAGSAC"/f"{i:03d}-ac_rs_7direct.json")
                gt = row["physical_time"]
                vals.append(dict(row, method="loma_affine_lm",rotation=gt["rotation"] if gt else 180.,
                        translation_axis=gt["translation_axis"] if gt else 180.,truth_available=gt is not None,
                        fit_ms=row["solver_ms"],feature_ms=0.,initial_solver_ms=0.,match_gpu=row["gpu"],refiner_gpu=""))
                if a.with_teacher:
                    for v in read(a.root/"rsvi-target-subset"/tag/dg):
                        if v["method"] in ("lk_sparse","lk_updated","gate_sparse","gate_dense"):
                            vals.append(dict(v,fit_ms=v["ms"],feature_ms=v["prepare_ms"],
                                             refiner_gpu="CPU" if v["method"].startswith("lk") else v["warp_gpu"]))
                assert len({v["truth_available"] for v in vals}) == 1
                for v in vals:
                    assert [v[k] for k in IDS] == key
                    v["pipeline_ms"] = sum(v[k] for k in ("match_ms","initial_solver_ms","feature_ms","fit_ms"))
                    for field in ("omega","model"):
                        if field in v: v[field] = json.dumps(v[field])
                    rows.append(v)
    return pd.DataFrame(rows), configs


def report(a):
    d, configs = collect(a)
    out = a.output
    out.mkdir(exist_ok=True,parents=True)
    d["angle"] = d[["rotation","translation_axis"]].max(axis=1)
    assert np.isfinite(d.angle).all() and not d.duplicated(IDS+["method"]).any()
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    scores = []
    for (seq,gap,name),g in d.groupby(["sequence","stride","method"]):
        assert len(g)==100
        v=g[g.truth_available]
        scores.append(dict(sequence=seq,stride=gap,method=name,pairs=len(g),scored=len(v),failures=int((~v.valid).sum()),
                      **{f"auc{k}":auc(v.angle,k) for k in (5,10,20)}))
    s=pd.DataFrame(scores)
    s.to_csv(out/"scores.csv",index=False)
    d.groupby(["method","match_gpu","refiner_gpu"])[["match_ms","initial_solver_ms","feature_ms","fit_ms","pipeline_ms"]].median().to_csv(out/"timing.csv")
    d[d.method.str.startswith("p2p")].groupby("method").agg(median_proposals=("original","median"),
          median_accepted=("accepted","median"),median_source_shift_px=("source_movement","median"),
          median_target_shift_px=("target_movement","median"),fallbacks=("fallback","sum")).to_csv(out/"diagnostics.csv")
    contrasts=[]
    for k in (5,10,20):
        w=s.groupby(["sequence","method"])[f"auc{k}"].mean().unstack()
        for name in w:
            for ref in ("loma_physical","romav2_physical","p2p_joint"):
                if name==ref: continue
                delta=(w[name]-w[ref]).to_numpy()
                ids=np.random.default_rng(248).integers(len(delta),size=(5000,len(delta)))
                lo,hi=np.quantile(delta[ids].mean(1),[.025,.975])
                contrasts.append(dict(threshold=k,method=name,baseline=ref,auc=w[name].mean(),base=w[ref].mean(),
                                       gain=delta.mean(),lo=lo,hi=hi,wins=(delta>0).sum(),recordings=len(w)))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    chart=s.groupby(["sequence","method"]).auc5.mean().unstack()
    ax=chart.plot(figsize=(6.8,3.9),marker="o")
    ax.set(xticks=chart.index,ylim=(0,1),ylabel="Pose AUC@5°",xlabel="TUM-RSVI recording")
    ax.legend(fontsize=8,ncol=2)
    ax.figure.tight_layout()
    ax.figure.savefig(out/"pose.png",dpi=150)
    print(chart.round(3).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs"))
    p.add_argument("--sequences",type=int,nargs="+",required=True)
    p.add_argument("--with-teacher",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    report(p.parse_args())
