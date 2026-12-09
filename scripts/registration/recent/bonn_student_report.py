"""Evaluate the frozen TUM patch models on the independently recorded Bonn sequences."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fetch_bonn import DYNAMIC
from rsvi_pose_report import auc

BASES = ("7ac_example", "7ac_affine_lm", "pose_only", "physical", "permuted")
BRANCHES = ("ensemble_both", "ensemble_correction", "ensemble_gate", "sparse_replay")
IDS = ("sequence", "stride", "pair", "source", "target")


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def collect(root, sequences):
    rows, configs = [], {}
    checkpoints = None
    for seq in sequences:
        for gap in (10, 20):
            tag = f"{seq}/stride{gap}"
            student = root/"bonn-rs-student"/tag
            folders = {family: root/name/tag for family, name in (("sparse","bonn-rs"),("dense","bonn-rs-romav2"))}
            cfg = load(student/"fit-config.json")
            sources = {family: {stage: load(path/(stage+"-config.json")) for stage in ("match","solve")}
                       for family, path in folders.items()}
            assert cfg["baseline"] == sources["sparse"]["solve"]
            assert cfg["prediction"]["sparse_match"] == sources["sparse"]["match"]
            configs[tag] = {"student":cfg, **sources}
            labels = cfg["prediction"]["checkpoints"]
            if checkpoints is None:
                checkpoints = labels
            assert labels == checkpoints and set(labels)=={"seed47-epoch05","seed89-epoch15","seed131-epoch05"}
            manifests = [load(path/"selection.json") for path in folders.values()]
            assert manifests[0] == manifests[1] and (manifests[0]["sequence"], manifests[0]["gap"]) == (seq, gap)
            assert cfg["prediction"]["pair_sha"] == digest(folders["sparse"]/"selection.json")
            pairs = manifests[0]["pairs"]
            assert len(pairs) == int((student/"fit.complete").read_text()) == 100
            assert all(int((p/"solve.complete").read_text()) == len(pairs) for p in folders.values())
            for i, pair in enumerate(pairs):
                keys = dict(sequence=seq, stride=gap, pair=i, source=pair["source"], target=pair["target"])
                common = dict(keys, source_time=pair["timestamps"][0], target_time=pair["timestamps"][1],
                              baseline_m=pair["baseline_m"], projection_fro=pair["projection_fro"])
                sparse = None
                for family, folder in folders.items():
                    base = load(folder/f"{i:03d}.json")
                    assert len(base)==len({r["method"] for r in base})==7
                    assert set(BASES).issubset(r["method"] for r in base)
                    for r in base:
                        assert (r["source"],r["target"])==(keys["source"],keys["target"])
                        if r["method"] not in BASES:
                            continue
                        if (family,r["method"]) == ("sparse","physical"):
                            sparse = r
                        rows.append(dict(common, method=family+"/"+r["method"], valid=r["valid"],
                            rotation=r["rotation"], translation_axis=r["translation_axis"], accepted=r["n_acs"],
                            model=json.dumps(r["model"]), match_gpu=sources[family]["match"]["gpu"],
                            match_ms=r["match_ms"], initial_ms=r["initial_ms"], fit_ms=r["ms"], prepare_ms=0., network_ms=0.))
                predictions = load(student/f"{i:03d}.json")
                assert len(predictions)==7 and {r["method"] for r in predictions} == set(labels)|set(BRANCHES)
                for r in predictions:
                    assert all(r[k]==keys[k] for k in IDS)
                    if r["method"]=="sparse_replay":
                        assert r["valid"]==sparse["valid"]
                        if r["valid"]:
                            np.testing.assert_allclose(r["model"],sparse["model"],atol=1e-7,rtol=0)
                    rows.append(dict(common, **{k:r[k] for k in ("method","valid","rotation","translation_axis","n_original",
                        "predicted_n","fallback","match_ms","initial_ms","prepare_ms","network_ms","fit_ms")},
                        accepted=r["n_acs"], model=json.dumps(r["model"]), match_gpu=cfg["prediction"]["gpu"]))
    return pd.DataFrame(rows),configs


def report(a):
    d, cfg = collect(a.root, ["static","static_close_far",*DYNAMIC] if not a.check_static else ["static"])
    assert not d.duplicated([*IDS,"method"]).any()
    assert np.isfinite(d[["rotation","translation_axis"]]).all().all()
    d["angle"]=d[["rotation","translation_axis"]].max(axis=1)
    times=["match_ms","initial_ms","prepare_ms","network_ms","fit_ms"]
    d["sum_ms"]=d[times].sum(axis=1)
    d["split"]=np.where(d.sequence.isin(DYNAMIC),"dynamic","static")
    if a.check_static:
        print("Verified methods and frame IDs on static",d.shape,flush=True)
        return
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"configs.json").write_text(json.dumps(cfg,indent=2)+"\n")
    scores=[]
    for (split,seq,gap,method),g in d.groupby(["split","sequence","stride","method"]):
        assert len(g)==100
        scores.append(dict(split=split,sequence=seq,stride=gap,method=method,failures=int((~g.valid).sum()),
                           fallbacks=g.fallback.sum(min_count=1), median_support=g.accepted.median(),
                           median_rotation=g.rotation.median(),median_translation_axis=g.translation_axis.median(),
                           **{f"auc{k}":auc(g.angle,k) for k in (5,10,20)}))
    s=pd.DataFrame(scores)
    s.to_csv(out/"recording_stride.csv",index=False)
    dyn=s.query("split=='dynamic'")
    metrics=["auc5","auc10","auc20"]
    summary=dyn.groupby("method")[metrics].mean().join(dyn.groupby("method").failures.sum())
    summary.to_csv(out/"dynamic.csv")
    d.groupby(["split","method","match_gpu"])[[*times,"sum_ms"]].median().to_csv(out/"timing.csv")
    contrasts=[]
    ix=np.random.default_rng(248).integers(24,size=(5000,24))
    for k in metrics:
        w=dyn.groupby(["sequence","method"])[k].mean().unstack()
        assert set(w.index)==set(DYNAMIC)
        for method in ("ensemble_both","seed47-epoch05","ensemble_gate","ensemble_correction"):
            for ref in ("sparse/physical","sparse/7ac_affine_lm","sparse/pose_only","dense/physical",
                        "dense/7ac_affine_lm","dense/pose_only","ensemble_gate","ensemble_correction"):
                if method==ref:continue
                diff=(w[method]-w[ref]).to_numpy()
                lo,hi=np.quantile(diff[ix].mean(1),[.025,.975])
                contrasts.append(dict(metric=k,method=method,baseline=ref,gain=diff.mean(),lo=lo,hi=hi,wins=int((diff>0).sum())))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    w=dyn.groupby(["sequence","method"]).auc5.mean().unstack()
    fig,ax=plt.subplots(figsize=(9,6),layout="constrained")
    delta=100*(w.ensemble_both-w["sparse/physical"]).sort_values()
    ax.barh(delta.index,delta,color=np.where(delta>=0,"#397775","#96644d"))
    ax.axvline(0,color="black",lw=.8)
    ax.set(xlabel="Student minus original sparse pose AUC@5° (percentage points)")
    ax.tick_params(axis="y",labelsize=8)
    fig.savefig(out/"recordings.png",dpi=160)
    print(summary.round(4).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs"))
    p.add_argument("--output",type=Path,default=Path("results/bonn_sparse_transfer"))
    p.add_argument("--check-static",action="store_true")
    report(p.parse_args())
