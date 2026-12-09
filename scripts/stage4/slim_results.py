"""Archive complete SLiM comparisons and reproduce the error integrals and latency frontier."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc as pose_auc
from summarize import auc as corner_auc

OUT=Path("results/stage4_slim")
ZIP=dict(method="gzip",mtime=0)


def pose(protocol):
    """Reconstruct both pose tables and verify every trial against the public pair IDs."""
    manifest = pd.read_csv("results/stage3_megadepth/manifest.csv")
    keys = {"megadepth": manifest[["stratum", "pair", "image1", "image2"]].values.tolist()}
    with np.load("data/scannet1500/test.npz") as scan:
        keys["scannet"] = scan["name"].tolist()
    root = Path("outputs/stage4-slim-pose-edge04")
    prefix = "stage4-slim-release-" if protocol == "native" else "stage4-slim-"
    frames, table, configs = [], [], {}
    for benchmark, expected in keys.items():
        folder = root / (prefix + benchmark)
        assert len(expected) == len(list(folder.glob("????.json"))) == 1500
        configs[benchmark] = json.loads((folder / "config.json").read_text())
        scores = json.loads((folder / "scores.json").read_text())
        rows = []
        for i, key in enumerate(expected):
            rec = json.loads((folder / f"{i:04d}.json").read_text())
            assert rec["index"] == i and rec["key"] == key
            for trial in rec["trials"]:
                rows.append(dict(benchmark=benchmark, i=i, pair=json.dumps(key, separators=(",", ":")), **trial))
        trials = pd.DataFrame(rows)
        assert np.isfinite(trials[["er", "et"]]).all().all()
        for budget in ("all", "500"):
            group = trials[trials.budget == budget]
            assert set(group.trial) == set(range(5)) and len(group) == 7500
            assert not group.duplicated(["i", "trial"]).any()
            sizes = group.groupby("i").n
            assert sizes.nunique().eq(1).all()
            errors = group[["er", "et"]].max(axis=1)
            aucs = [100 * float(pose_auc(errors, k)) for k in (5, 10, 20)]
            failures = int((~group.valid).sum())
            np.testing.assert_allclose(aucs, scores[budget]["auc"], rtol=1e-11)
            assert failures == scores[budget]["failures"]
            table.append(dict(benchmark=benchmark, budget=budget, pairs=1500, trials=len(group),
                              failed_trials=failures, median_points=sizes.first().median(),
                              **dict(zip(("auc5", "auc10", "auc20"), aucs, strict=True))))
        frames.append(trials)
    pd.concat(frames).to_csv(OUT / f"pose-{protocol}-trials.csv.gz", index=False, compression=ZIP)
    pd.DataFrame(table).to_csv(OUT / f"pose-{protocol}.csv", index=False)
    (OUT / f"pose-{protocol}-configs.json").write_text(json.dumps(configs, indent=2, sort_keys=True) + "\n")


def validation_controls():
    from slim_plan import PLAN, STORE
    folder=STORE/"validation-control-edge04"
    config=json.loads((folder/"config.json").read_text())
    scores=json.loads((folder/"scores.json").read_text())
    pairs=np.load(PLAN/"validation.npy")
    metadata=json.loads((PLAN/"images.json").read_text())
    assert len(pairs)==scores["pairs"]==4400 and sha256(pairs.tobytes()).hexdigest()==config["validation_sha256"]
    rows=[]
    for i,(a,b) in enumerate(pairs):
        r=json.loads((folder/f"{i:04d}.json").read_text())
        assert r["i"]==i and r["ids"]==[a,b] and set(r["errors"])==set(scores["scores"])
        scene=metadata[a][0].split("/")[0]
        assert metadata[b][0].split("/")[0]==scene and 0<=r["recoverable"]<=r["depth_valid"]<=r["n"]<=500
        rows.append(dict(i=i,scene=scene,source_image=metadata[a][0],target_image=metadata[b][0],
                  n=r["n"],depth_valid=r["depth_valid"],recoverable=r["recoverable"],
                  coords_sha256=r["coords_sha256"],**r["errors"]))
    table=pd.DataFrame(rows)
    assert set(table.scene)==set(json.loads((PLAN/"summary.json").read_text())["val_scenes"])
    table.to_csv(OUT/"validation-control-pairs.csv.gz",index=False,compression=ZIP)
    scene_ids=list(table.groupby("scene",sort=True).indices.values())
    reports=[]
    arms=list(scores["scores"])
    thresholds=(5,10,20)
    for label,subset in [("all",table),*table.groupby("scene",sort=True)]:
        for arm in arms:
            errors=subset[arm].fillna(90).to_numpy()
            values=[float(100*pose_auc(errors,t)) for t in thresholds]
            failures=int(subset[arm].isna().sum())
            if label=="all":
                np.testing.assert_allclose(values,scores["scores"][arm]["auc"])
                assert failures==scores["scores"][arm]["failed"]
            reports.append(dict(scene=label,method=arm,pairs=len(subset),failures=failures,
                         **{f"auc{t}":v for t,v in zip(thresholds,values,strict=True)}))
    summary=pd.DataFrame(reports)
    summary.to_csv(OUT/"validation-control.csv",index=False)

    # Each draw samples whole scenes and preserves all rows and arms for each sampled scene.
    rng=np.random.default_rng(20261209)
    draws=2000
    boot=np.empty((draws,len(arms)))
    errors=table[arms].fillna(90).to_numpy().T
    for draw in range(draws):
        idx=np.concatenate([scene_ids[j] for j in rng.integers(len(scene_ids),size=len(scene_ids))])
        boot[draw]=100*pose_auc(errors[:,idx],5)
    full=summary[summary.scene=="all"].set_index("method")
    differences=[]
    for a,b in (("parent","initial"),("oracle_location","parent"),("oracle_mask","parent"),
                ("oracle_mask_location","parent"),("oracle_mask_location","oracle_mask")):
        lo,hi=np.percentile(boot[:,arms.index(a)]-boot[:,arms.index(b)],(2.5,97.5))
        differences.append(dict(method=a,reference=b,pairs=len(pairs),scenes=len(scene_ids),
                           delta_auc5_pp=full.at[a,"auc5"]-full.at[b,"auc5"],ci95_lower_pp=lo,ci95_upper_pp=hi,
                           resampling="paired scene bootstrap, percentile",draws=draws,seed=20261209))
    pd.DataFrame(differences).to_csv(OUT/"validation-control-deltas.csv",index=False)


def dense():
    rows=[]
    manifest=pd.read_csv("results/stage3_megadepth/manifest.csv")
    keys=manifest[["stratum","pair","image1","image2"]].values.tolist()
    for preset in ("fast","mega1500"):
        folder=Path("outputs/stage4-mega-dense-refit")/preset
        assert (folder/"fit.complete").read_text().strip()=="1500"
        for i,key in enumerate(keys):
            record=json.loads((folder/f"{i:04d}.json").read_text())
            assert record["i"]==i and record["key"]==key
            assert len(record["rows"])==15
            rows.extend(dict(preset=preset,i=i,**r) for r in record["rows"])
    trials=pd.DataFrame(rows)
    assert not trials.duplicated(["preset","i","method","trial"]).any()
    trials.to_csv(OUT/"megadepth-dense-refit-trials.csv.gz",index=False,compression=ZIP)
    table=[]
    for (preset,method),g in trials.groupby(["preset","method"]):
        assert len(g)==7500 and np.isfinite(g[["er","et"]]).all().all()
        e=g[["er","et"]].max(axis=1)
        table.append(dict(preset=preset,method=method,pairs=1500,trials=len(g),failures=int((~g.valid).sum()),
            **{f"auc{k}":100*pose_auc(e,k) for k in (5,10,20)}))
    pd.DataFrame(table).to_csv(OUT/"megadepth-dense-refit.csv",index=False)


def hp():
    folder=Path("outputs/stage4-edge04-slim-hpatches")
    records=[r for p in sorted(folder.glob("????.json")) for r in json.loads(p.read_text())]
    data=pd.DataFrame(records)
    models=("slim","affineloma")
    index=["split","scene","frame","seed"]
    assert len(data)==1080 and not data.duplicated(["method",*index]).any()
    first=data[data.method==models[0]].set_index(index).sort_index()
    second=data[data.method==models[1]].set_index(index).sort_index()
    assert first.index.equals(second.index)
    data.to_csv(OUT/"hpatches-pairs.csv.gz",index=False,compression=ZIP)
    table=[]
    for r in json.loads((folder/"scores.json").read_text()):
        g=data[data.method==r["method"]]
        if r["split"]!="all":
            g=g[g.split==r["split"]]
        assert len(g)==r["pairs"]
        scores=corner_auc(g.error.fillna(np.inf),(3,5,10))
        np.testing.assert_allclose(scores,r["auc"])
        table.append(dict(method=r["method"],split=r["split"],pairs=len(g),failures=int((~g.valid).sum()),
                **dict(zip(("auc3","auc5","auc10"),scores,strict=True)),
                **{k+"_"+p:r[k][j] for k in ("end_to_end_ms","read_ms","match_ms","solve_ms","budget_used")
                   for j,p in enumerate(("median","p90"))}))
    table=pd.DataFrame(table)
    table.to_csv(OUT/"hpatches-comparison.csv",index=False)
    shutil.copyfile(folder/"config.json",OUT/"hpatches-config.json")
    fig,ax=plt.subplots(figsize=(6,3.8),layout="constrained")
    g=table[table.split=="all"].sort_values("end_to_end_ms_median")
    ax.plot(g.end_to_end_ms_median,g.auc3,color="#315e79",marker="o")
    for row in g.itertuples():
        ax.annotate(row.method,(row.end_to_end_ms_median,row.auc3),xytext=(0,9),textcoords="offset points",ha="center")
    ax.set(xlim=(0,g.end_to_end_ms_median.max()*1.2),ylim=(54,65),xlabel="Median end-to-end latency (ms, RTX 4090 D)",
           ylabel="Corner AUC at 3 px (%)",title="HPatches, 108 sequences and 540 pairs")
    fig.savefig(OUT/"hpatches-latency.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("result",choices=("hpatches","megadepth-dense","pose-common","pose-native","validation-controls"))
    result = parser.parse_args().result
    if result=="validation-controls":
        validation_controls()
    elif result.startswith("pose-"):
        pose(result.removeprefix("pose-"))
    elif result == "hpatches":
        hp()
    else:
        dense()
