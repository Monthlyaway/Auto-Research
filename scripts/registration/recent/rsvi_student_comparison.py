"""Join complete held-out predictions and independently measured deployment costs."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc
from rsvi_two_frame_report import IDS


def read(path):
    return pd.read_csv(path/"pairs.csv.gz", usecols=IDS+["method","valid","truth_available","angle"])


def report(root, out):
    full = read(root/"rsvi_student_holdout")
    p2p = read(root/"rsvi_patch2pix_confirm")
    parents = sorted(set(full.method)&set(p2p.method))
    a = full[full.method.isin(parents)].set_index(IDS+["method"]).sort_index()
    b = p2p[p2p.method.isin(parents)].set_index(IDS+["method"]).sort_index()
    pd.testing.assert_frame_equal(a[b.columns], b)
    d = pd.concat([full,p2p[p2p.method=="p2p_confident"]],ignore_index=True)
    all_ids = full[IDS].drop_duplicates().sort_values(IDS).reset_index(drop=True)
    assert len(all_ids) == 1000 and sorted(all_ids.sequence.unique()) == list(range(6,11))
    assert d.truth_available.all() and np.isfinite(d.angle).all()
    for _, rows in d.groupby("method"):
        pd.testing.assert_frame_equal(rows[IDS].sort_values(IDS).reset_index(drop=True),all_ids)
    cost = pd.read_csv(root/"rsvi_deployed_latency/timing.csv")
    aliases = full[full.method.str.startswith("seed47-")].method.unique()
    assert len(aliases)==1
    cost["method"] = cost.method.replace({"single47":aliases[0]})
    replay = pd.read_csv(root/"rsvi_deployed_latency/pairs.csv.gz")
    replay["method"] = replay.method.replace({"single47":aliases[0]})
    timed = d.merge(replay[IDS+["method","angle"]],on=IDS+["method"],validate="one_to_one",suffixes=("","_replay"))
    assert len(timed) == 700
    timed["archive_angle_diff"] = (timed.angle - timed.angle_replay).abs()
    cells = []
    for (seq, stride, method), rows in d.groupby(["sequence","stride","method"]):
        assert len(rows) == 100
        cells.append(dict(sequence=seq,stride=stride,method=method,failures=int((~rows.valid).sum()),
                          **{f"auc{k}":auc(rows.angle,k) for k in (5,10,20)}))
    cells = pd.DataFrame(cells)
    metrics = ["auc5","auc10","auc20"]
    table = cells.groupby("method")[metrics].mean().join(cells.groupby("method").failures.sum()).reset_index()
    table["pairs"] = 1000
    table = table.merge(cost[["method","wall_ms_p50","wall_ms_p90","gpu","replay_auc5"]],how="left",on="method",validate="one_to_one")
    clustered = cells.groupby(["sequence","method"])[metrics].mean()
    contrasts = []
    idx = np.random.default_rng(248).integers(5,size=(5000,5))
    for k in (5,10,20):
        p = clustered[f"auc{k}"].unstack()
        for method in p:
            for ref in ("p2p_confident","loma_physical","romav2_physical","lk_updated","gate_dense","ensemble_correction","ensemble_gate"):
                if method==ref: continue
                diff = (p[method]-p[ref]).to_numpy()
                lo,hi = np.quantile(diff[idx].mean(1),[.025,.975])
                contrasts.append(dict(method=method,reference=ref,threshold=k,gain=diff.mean(),lo=lo,hi=hi,wins=int((diff>0).sum()),recordings=len(diff)))
    out.mkdir(parents=True,exist_ok=True)
    table.to_csv(out/"main.csv",index=False)
    cells.to_csv(out/"recording_stride.csv",index=False)
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    timed.to_csv(out/"archive_replay.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    labels = {"romav2_physical":"RoMa v2 precise","loma_affine_lm":"AffineLoMa + affine LM","loma_physical":"AffineLoMa",
              "p2p_confident":"Patch2Pix","lk_updated":"LK",aliases[0]:"Student, one seed","ensemble_both":"Student, three seeds"}
    fig,axes = plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    for name, label in labels.items():
        row = table[table.method==name].iloc[0]
        axes[0].plot([row.wall_ms_p50,row.wall_ms_p90],[100*row.auc5]*2,color="0.78",zorder=1)
        axes[0].scatter(row.wall_ms_p50,100*row.auc5,label=label,s=40,zorder=2)
    axes[0].set(xlabel="End-to-end time on RTX 4090 D (ms, median to p90)",ylabel="Full held-out pose AUC@5° (%)")
    axes[0].legend(fontsize=8)
    w = clustered.auc5.unstack()
    for name in ("loma_physical","p2p_confident","ensemble_both","romav2_physical"):
        axes[1].plot(w.index,100*w[name],marker="o",label=labels[name])
    axes[1].set(xticks=w.index,xlabel="Held-out TUM-RSVI recording",ylabel="Pose AUC@5° (%)")
    axes[1].legend(fontsize=8)
    fig.savefig(out/"frontier.png",dpi=165)
    print(table[["method","auc5","auc10","auc20","wall_ms_p50","wall_ms_p90"]].round(3).to_string(index=False))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("results"))
    p.add_argument("--output",type=Path,default=Path("results/rsvi_student_main"))
    a=p.parse_args()
    report(a.root,a.output)
