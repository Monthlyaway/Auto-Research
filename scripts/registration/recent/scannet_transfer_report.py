"""Score saved five-trial ScanNet predictions with the native pose metrics."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(p).resolve()) for p in ("artifacts/recent/romav2/source/src", "artifacts/recent/LoMa/source/src")]
from romav2.geometry import compute_pose_error, pose_auc
from loma.geometry import compute_pose_error as loma_pose_error, pose_auc as loma_auc

THRESHOLDS = (5, 10, 20)


def bootstrap_auc(errors, scenes, weights, threshold):
    """Exact release trapezoid integral for equally sized or repeated scene clusters."""
    good = errors < threshold
    inv, scene = np.unique(scenes, return_inverse=True)
    total = np.bincount(scene, minlength=len(inv))
    mass = np.bincount(scene[good], weights=1-errors[good]/threshold, minlength=len(inv))
    maxima = np.zeros(len(inv))
    np.maximum.at(maxima, scene[good], errors[good])
    # Linear interpolation adds half the last included error divided by n*t
    # to the empirical step-CDF integral, including when errors repeat.
    return (weights @ mass + .5*np.where(weights > 0, maxima, 0).max(1)/threshold) / (weights @ total)


def collect(root, families, names, truth):
    rows, configs = [], {}
    for family in families:
        folder = root/family
        assert int((folder/"complete").read_text()) == len(names) == 1500
        cfg = json.loads((folder/"config.json").read_text())
        assert cfg["matcher"]["family"] == family and cfg["shuffles"] == 5
        configs[family] = cfg
        native_error = loma_pose_error if family == "affineloma" else compute_pose_error
        variants = ["all_native","raw_native","raw_central","raw_rows","raw_shuffled"]
        if family == "affineloma":
            variants += [f"{m}_{f}" for m in ("student","patch2pix") for f in ("native","rows","central")]
        expected = {(t, v) for t in range(5) for v in variants}
        for i, (key, pose) in enumerate(zip(names, truth, strict=True)):
            obj = json.loads((folder/f"{i:04d}.json").read_text())
            assert (obj["i"], obj["family"], obj["key"]) == (i, family, key.tolist())
            assert len(obj["rows"]) == len(expected) and {(r["trial"],r["method"]) for r in obj["rows"]} == expected
            target = pose.reshape(3,4)
            for record in obj["rows"]:
                r = dict(record)
                m = r.pop("model")
                assert r["valid"] == (m is not None)
                t, rot = native_error(np.array(m)[:3], np.array(m)[3], target[:,:3], target[:,3]) if m is not None else (90.,90.)
                assert np.isfinite([t,rot]).all()
                rows.append(dict(family=family, scene=int(key[0]), frame1=int(key[2]), frame2=int(key[3]), i=i,
                                 **r, rotation=rot, translation_axis=t, angle=max(t,rot)))
    return pd.DataFrame(rows), configs


def report(a):
    with np.load(a.labels) as z:
        names, truth = z["name"], z["rel_pose"]
    d, cfgs = collect(a.root, a.families, names, truth)
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    (out/"configs.json").write_text(json.dumps(cfgs, indent=2)+"\n")
    d.to_csv(out/"trials.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    d["name"] = d.family+"/"+d.method
    scenes = np.unique(names[:,0])
    assert len(scenes) == 100
    weights = np.random.default_rng(248).multinomial(len(scenes), np.full(len(scenes),1/len(scenes)), size=5000)
    ones = np.ones((1,len(scenes)), dtype=int)
    tables, scores, bootstrap = [], {}, {}
    for name, rows in d.groupby("name"):
        cell = rows.sort_values(["i","trial"])
        native = loma_auc if cell.family.iloc[0] == "affineloma" else pose_auc
        errors, clusters = cell.angle.to_numpy(), cell.scene.to_numpy()
        assert len(cell) == 7500
        scores[name] = np.array(native(errors, THRESHOLDS))
        bootstrap[name] = []
        for k, score in zip(THRESHOLDS, scores[name], strict=True):
            np.testing.assert_allclose(bootstrap_auc(errors,clusters,ones,k),score,atol=1e-12,rtol=0)
            bootstrap[name].append(bootstrap_auc(errors,clusters,weights,k))
        tables.append(dict(name=name, pairs=cell.i.nunique(), trials=len(cell), failures=int((~cell.valid).sum()),
                           **dict(zip(["auc5","auc10","auc20"],scores[name],strict=True)),
                           median_points=cell.n.median(), **{k:cell[k].median() for k in ("match_ms","feature_ms","initial_ms","fit_ms")}))
    s = pd.DataFrame(tables)
    s.to_csv(out/"summary.csv", index=False)
    contrasts = []
    for name in scores:
        family, method = name.split("/")
        mode = method.rsplit("_", 1)[-1]
        bases = {family+"/all_native", family+"/raw_native"}
        if mode in ("central","rows","shuffled"):
            bases |= {family+"/raw_central",family+"/raw_shuffled"}
        if method.startswith(("student_", "patch2pix_")):
            bases |= {family+"/raw_"+mode, family+"/patch2pix_"+mode}
        if "romav2/all_native" in scores:
            bases.add("romav2/all_native")
        for ref in sorted(bases-{name}):
            diff = np.asarray(bootstrap[name])-np.asarray(bootstrap[ref])
            for j, k in enumerate(THRESHOLDS):
                lo, hi = np.quantile(diff[j],[.025,.975])
                contrasts.append(dict(method=name, baseline=ref, threshold=k, gain=scores[name][j]-scores[ref][j],
                                      lo=lo, hi=hi, paired_scenes=len(scenes)))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    fig, ax = plt.subplots(figsize=(8, max(3,.26*len(s))),layout="constrained")
    plot = s.sort_values("auc5")
    ax.barh(plot.name, 100*plot.auc5, color=["#427a83" if n.startswith("romav2") else "#98614b" for n in plot.name])
    ax.set(xlabel="ScanNet-1500 pose AUC@5° (%)")
    fig.savefig(out/"pose.png",dpi=160)
    print(s[["name","auc5","auc10","auc20","failures"]].round(4).to_string(index=False))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs/scannet1500-solvers"))
    p.add_argument("--labels",type=Path,default=Path("data/scannet1500/test.npz"))
    p.add_argument("--families",nargs="+",choices=["affineloma","romav2"],default=["romav2","affineloma"])
    p.add_argument("--output",type=Path,default=Path("results/scannet1500_transfer"))
    report(p.parse_args())
