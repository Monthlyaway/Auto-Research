"""Pair the angular mode constraints, gyro diagnostics and data conditioning by recording."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc
from rsvi_two_frame_report import IDS


def angle_diagnostics(w, gyro, r):
    def vectors(v):
        a, b = r @ v[0], v[1]
        return {"first":a, "second":b, "common":(a+b)/2, "difference":(b-a)/2}
    estimated, observed = vectors(w), vectors(gyro)
    values = {}
    for mode, prediction in estimated.items():
        target = observed[mode]
        denom = np.linalg.norm(prediction)*np.linalg.norm(target)
        values[mode+"_cos"] = np.clip(prediction @ target/denom,-1,1) if denom>1e-15 else np.nan
        values[mode+"_rad"] = np.linalg.norm(prediction)
        values[mode+"_gyro_rad"] = np.linalg.norm(target)
        values[mode+"_error_rad"] = np.linalg.norm(prediction-target)
    return values


def collect(a):
    rows, diagnostics, configs = [], [], {}
    for seq in a.sequences:
        for gap in (10,20):
            tag = f"seq{seq}/cam1/stride{gap}"
            mode = a.modes/tag
            original = a.full/tag
            cfg = json.loads((mode/"config.json").read_text())
            assert cfg["full"] == json.loads((original/"config.json").read_text())
            configs[tag] = cfg
            expected = cfg["full"]["extractor"]["pairs"]
            assert len(expected)==len(set(map(tuple,expected)))==100
            for i, labels in enumerate(expected):
                ids = (seq,"cam1",gap,i,*[int(val.split("_")[1]) for val in labels])
                key = dict(zip(IDS,ids,strict=True))
                raw = json.loads((mode/f"{i:03d}.json").read_text())
                baseline = {v["method"]:v for v in json.loads((original/f"{i:03d}.json").read_text())}
                gyro = np.array(baseline["gyro_rates"].get("omega",[]))
                data = raw["conditioning"]
                diag = dict(**key)
                if data:
                    assert data["gyro_omega"] == gyro.tolist()
                    assert data["full_omega"] == baseline["physical"]["omega"]
                    for name in ("common","difference","joint"):
                        sv = data[name+"_sv"]
                        assert np.all(np.diff(sv)<=0) and min(sv)>=0
                        diag.update({f"{name}_sv{j+1}":v for j,v in enumerate(sv)})
                    for j in (1,2,3):
                        diag[f"common_over_diff_sv{j}"] = diag[f"common_sv{j}"]/max(diag[f"difference_sv{j}"],1e-12)
                    diag["row_disparity"] = data["median_abs_row_diff"]
                diagnostics.append(diag)
                fits = [baseline[k] for k in ("pose_only","physical","gyro_rates")] + raw["fits"]
                assert len({v["truth_available"] for v in fits})==1 and len({v["method"] for v in fits})==6
                for v in fits:
                    assert tuple(v[k] for k in IDS)==ids
                    est = {k:v[k] for k in ("method","valid","truth_available","rotation","translation_axis",
                                              "ms","match_ms","match_gpu","initial_solver_ms","n_acs","status") if k in v}
                    est["pipeline_ms"] = sum(est[k] for k in ("ms","match_ms","initial_solver_ms"))
                    if v["valid"] and gyro.shape==(2,3):
                        est.update(angle_diagnostics(np.array(v["omega"]),gyro,np.array(v["model"])[:3]))
                        est["omega"] = json.dumps(v["omega"])
                    rows.append(dict(**key,**est))
    return pd.DataFrame(rows),pd.DataFrame(diagnostics),configs


def report(a):
    d,diag,cfg = collect(a)
    out = a.output
    out.mkdir(parents=True,exist_ok=True)
    d["angle"] = d[["rotation","translation_axis"]].max(axis=1)
    compression = {"method":"gzip","mtime":0}
    d.to_csv(out/"pairs.csv.gz",index=False,compression=compression)
    diag.to_csv(out/"spectra.csv.gz",index=False,compression=compression)
    (out/"configs.json").write_text(json.dumps(cfg,indent=2)+"\n")
    cells = []
    for (seq,gap,method),g in d.groupby(["sequence","stride","method"]):
        assert len(g)==100
        truth = g.query("truth_available")
        cols = [c for c in g if c.endswith(("_cos","_rad"))]
        row = {name:g[name].median() for name in cols if g[name].notna().any()}
        cells.append(dict(sequence=seq,stride=gap,method=method,pairs=len(g),scored=len(truth),
                    failures=int((~g.valid).sum()),hit_iteration_limit=int(g["status"].eq(0).sum()),**row,
                    **{f"auc{k}":auc(truth.angle,k) for k in (5,10,20)}))
    cells = pd.DataFrame(cells)
    cells.to_csv(out/"scores.csv",index=False)
    metrics = [c for c in cells if c.startswith("auc") or c.endswith(("_cos","_rad"))]
    by_seq = cells.groupby(["sequence","method"])[metrics].mean()
    by_seq.groupby("method").mean().to_csv(out/"aggregate.csv")
    delta = []
    for k in (5,10,20):
        wide = by_seq[f"auc{k}"].unstack()
        for method in ("common","differential","shrink_common","pose_only","gyro_rates"):
            diff = wide[method]-wide["physical"]
            lo,hi=np.nan,np.nan
            if len(diff)>1:
                sample=np.random.default_rng(248).integers(len(diff),size=(5000,len(diff)))
                lo,hi=np.quantile(diff.to_numpy()[sample].mean(1),[.025,.975])
            delta.append(dict(method=method,threshold=k,reference="physical",n_recordings=len(diff),change=diff.mean(),
                              low=lo,high=hi,wins=int((diff>0).sum())))
    pd.DataFrame(delta).to_csv(out/"contrasts.csv",index=False)
    columns = [c for c in diag if c not in IDS]
    geom = diag.groupby(["sequence","stride"])[columns].median()
    geom.to_csv(out/"conditioning.csv")
    d.groupby(["method","match_gpu"]).agg(pairs=("pair","size"),match_ms=("match_ms","median"),
                initial_ms=("initial_solver_ms","median"),fit_ms=("ms","median"),pipeline_ms=("pipeline_ms","median")).to_csv(out/"timing.csv")
    order = ["pose_only","common","differential","shrink_common","physical"]
    fig, axes = plt.subplots(1,2,figsize=(9.2,3.6),layout="constrained")
    by_seq.auc5.unstack()[order].plot.bar(ax=axes[0],fontsize=8,rot=0)
    axes[0].set(ylabel="Pose AUC@5°",xlabel="Recording",ylim=(0,1))
    axes[0].legend(fontsize=7,ncol=2)
    for name in ("common","difference"):
        values = geom[[f"{name}_sv{j}" for j in (1,2,3)]].to_numpy()
        for g in values: axes[1].plot([1,2,3],g,alpha=.17,color="C0" if name=="common" else "C1")
        axes[1].plot([1,2,3],np.median(values,axis=0),"-o",label=name,color="C0" if name=="common" else "C1")
    axes[1].set(yscale="log",xticks=[1,2,3],xlabel="Singular value index",ylabel="Residual sensitivity (px/rad)")
    axes[1].legend()
    fig.savefig(out/"modes.png",dpi=160)
    print(by_seq.auc5.unstack().round(3).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequences",type=int,nargs="+",required=True)
    p.add_argument("--modes",type=Path,default=Path("outputs/rsvi-modes-release"))
    p.add_argument("--full",type=Path,default=Path("outputs/rsvi-fit-bearings"))
    p.add_argument("--output",type=Path,required=True)
    report(p.parse_args())
