"""Score selected sparse patch students against their fixed pose and coordinate controls."""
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


def coordinate_rows(predictions, labels, teacher, focal, ids, ensemble):
    with np.load(predictions) as p, np.load(teacher) as t:
        assert list(p["ids"]) == list(t["ids"]) == ids
        original = t["sparse_original"][:, 2:]
        delta = (t["sparse_target"] - original) * focal
        accepted = (np.linalg.norm(delta, axis=1) <= 5.) & (t["sparse_overlap"] >= .5)
        outputs = {name: p[name] for name in labels}
    if ensemble:
        outputs["ensemble_both"] = np.mean(list(outputs.values()), axis=0)
    rows = []
    for name, value in outputs.items():
        assert value.shape == (len(delta), 3) and np.isfinite(value).all()
        keep = value[:, 2] >= .5
        fallback = keep.sum() < 12
        base = np.linalg.norm(delta, axis=1)
        err = np.linalg.norm(delta - value[:, :2], axis=1)
        rows.append(dict(method=name, points=len(delta), teacher_n=int(accepted.sum()),
                         predicted_n=int(keep.sum()), tp=int((accepted & keep).sum()), fallback=bool(fallback),
                         raw_accepted_sum_px=base[accepted].sum(), corrected_accepted_sum_px=err[accepted].sum(),
                         deployed_accepted_sum_px=(base if fallback else err)[accepted & (keep | fallback)].sum(),
                         deployed_accepted_n=int((accepted & (keep | fallback)).sum())))
    return rows


def baselines(root, tag, i):
    filename = f"{i:03d}.json"
    subset = read(root/"rsvi-target-subset"/tag/filename)
    rows = []
    for family in ("loma","romav2"):
        records = read(root/("rsvi-fit-"+family)/tag/filename)
        v, = [r for r in records if r["method"] == "physical"]
        rows.append(dict(v, method=family+"_physical", fit_ms=v["ms"]))
    for r in subset:
        if r["method"] in ("lk_sparse","lk_updated","gate_sparse","gate_dense"):
            rows.append(dict(r, fit_ms=r["ms"], feature_ms=r["prepare_ms"],
                             student_gpu=r["warp_gpu"] if r["method"].startswith("gate") else "CPU"))
    r = read(root/"rsvi-loma-affine-lm"/tag/"MAGSAC"/f"{i:03d}-ac_rs_7direct.json")
    gt = r["physical_time"]
    rows.append(dict(r, method="loma_affine_lm", truth_available=gt is not None,
                     rotation=gt["rotation"] if gt else 180., translation_axis=gt["translation_axis"] if gt else 180.,
                     initial_solver_ms=0., fit_ms=r["solver_ms"], match_gpu=r["gpu"]))
    return rows


def collect(root, smoke):
    scores, coordinates, configs = [], [], {}
    evaluation = root/"rsvi-student-eval"
    if smoke:
        sequences, branch = (4,), "validation-seed47"
    else:
        selection = read(evaluation/"selection.json")
        assert selection["training"] == [1,2,3] and selection["validation"] == [4,5] and selection["test"] == list(range(6,11))
        configs["selection"] = selection
        sequences, branch = selection["test"], "test-ensemble"
    for seq in sequences:
        for gap in (10,20):
            tag = f"seq{seq}/cam1/stride{gap}"
            folder = evaluation/branch/tag
            cfg = read(folder/"predict-config.json")
            assert int((folder/"fit.complete").read_text()) == 100
            teacher = root/"rsvi-target-swap"/tag
            teacher_cfg = read(teacher/"config.json")
            assert cfg["features"]["extractor"] == teacher_cfg["sparse"]
            configs[tag] = dict(prediction=cfg, teacher=teacher_cfg)
            labels = list(cfg["checkpoints"])
            if not smoke:
                assert set(labels) == {f"seed{s}-epoch{e:02d}" for s,e in selection["epochs"].items()}
            for i, ids in enumerate(teacher_cfg["sparse"]["pairs"]):
                if smoke and i >= 2:
                    break
                key = (seq, "cam1", gap, i, *[int(x.split("_")[1]) for x in ids])
                pair_ids = dict(zip(IDS,key,strict=True))
                data = coordinate_rows(folder/f"{i:03d}.npz", labels, teacher/f"{i:03d}.npz",
                                       cfg["features"]["focal"], ids, not smoke)
                coordinates.extend(dict(**pair_ids, **c) for c in data)
                learned = read(folder/f"{i:03d}.json")
                expected = set(labels) if smoke else set(labels) | {"ensemble_"+v for v in ("both","gate","correction")}
                assert {r["method"] for r in learned} == expected
                for c in data:
                    row, = [r for r in learned if r["method"] == c["method"]]
                    assert (row["n_original"],row["predicted_n"],row["fallback"]) == (c["points"],c["predicted_n"],c["fallback"])
                combined = learned + baselines(root,tag,i)
                assert len({r["method"] for r in combined}) == len(combined)
                assert len({r["truth_available"] for r in combined}) == 1
                for r in combined:
                    assert tuple(r[k] for k in IDS) == key
                    assert np.isfinite([r["rotation"],r["translation_axis"]]).all()
                    if not r["valid"] and r["truth_available"]:
                        assert r["rotation"] == r["translation_axis"] == 180.
                    for k in ("omega","model"):
                        if k in r: r[k] = json.dumps(r[k])
                    r["pipeline_ms"] = sum(r.get(k,0.) for k in ("match_ms","initial_solver_ms","feature_ms","network_ms","fit_ms"))
                    scores.append(r)
    return pd.DataFrame(scores), pd.DataFrame(coordinates), configs


def report(a):
    d, c, configs = collect(a.root,a.smoke)
    out = a.output
    out.mkdir(exist_ok=True,parents=True)
    (out/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    d["angle"] = d[["rotation","translation_axis"]].max(axis=1)
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    c.to_csv(out/"coordinate_pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    coord = c.groupby(["sequence","stride","method"]).sum(numeric_only=True)
    coord = coord.drop(columns=["source_ns","target_ns","pair"])
    for name in ("raw","corrected"):
        coord[f"{name}_teacher_accepted_epe_px"] = coord[f"{name}_accepted_sum_px"]/coord.teacher_n
    coord["deployed_teacher_accepted_epe_px"] = coord.deployed_accepted_sum_px/coord.deployed_accepted_n
    coord["precision"] = coord.tp/coord.predicted_n
    coord["recall"] = coord.tp/coord.teacher_n
    coord.to_csv(out/"coordinates.csv")
    cells = []
    for (seq,gap,method),rows in d.groupby(["sequence","stride","method"]):
        assert len(rows) == (2 if a.smoke else 100)
        g = rows[rows.truth_available]
        cells.append(dict(sequence=seq,stride=gap,method=method,pairs=len(rows),scored=len(g),
                          failures=int((~g.valid).sum()),median_rotation=g.rotation.median(),
                          median_translation_axis=g.translation_axis.median(),
                          **{f"auc{k}":auc(g.angle,k) for k in (5,10,20)}))
    scores = pd.DataFrame(cells)
    scores.to_csv(out/"scores.csv",index=False)
    d.groupby(["method","match_gpu","student_gpu"],dropna=False)[["match_ms","initial_solver_ms","feature_ms",
              "network_ms","fit_ms","pipeline_ms"]].median().to_csv(out/"timing.csv")
    comparisons = []
    for k in (5,10,20):
        w = scores.groupby(["sequence","method"])[f"auc{k}"].mean().unstack()
        for name in w:
            for ref in ("loma_physical","loma_affine_lm","romav2_physical","lk_updated","gate_dense"):
                if name == ref: continue
                delta = (w[name] - w[ref]).to_numpy()
                ix = np.random.default_rng(248).integers(len(w),size=(5000,len(w)))
                ci = np.quantile(delta[ix].mean(axis=1),[.025,.975]) if len(w)>1 else (np.nan,np.nan)
                comparisons.append(dict(threshold=k,method=name,reference=ref,auc=w[name].mean(),base=w[ref].mean(),
                    gain=delta.mean(),lo=ci[0],hi=ci[1],wins=int((delta>0).sum()),recordings=len(w)))
    pd.DataFrame(comparisons).to_csv(out/"contrasts.csv",index=False)
    if not a.smoke:
        chart=scores.groupby(["sequence","method"]).auc5.mean().unstack()
        fig,ax=plt.subplots(figsize=(7,4), layout="constrained")
        chart[["loma_affine_lm","loma_physical","ensemble_both","lk_updated","gate_dense","romav2_physical"]].plot(marker="o",ax=ax)
        ax.set(xlabel="Held-out TUM-RSVI recording",ylabel="Pose AUC@5°",xticks=chart.index,ylim=(0,1))
        ax.legend(fontsize=8,ncol=2)
        fig.savefig(out/"pose.png",dpi=165)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs"))
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    report(p.parse_args())
