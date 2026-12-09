"""Score all dense precision presets and controls under the released ScanNet protocol."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scannet_transfer_report import THRESHOLDS, bootstrap_auc, compute_pose_error, pose_auc


def collect(root, labels):
    with np.load(labels) as data:
        keys, poses = data["name"], data["rel_pose"].reshape(-1,3,4)
    assert len(keys) == len(poses) == 1500
    rows, configs = [], {}
    variants = {"native", "symmetric_identity", "identity", "cov", "shuffle", "angular_cov"}
    expected = {(t,v) for t in range(5) for v in variants}
    for preset in ("fast","turbo","scannet1500"):
        cell = root/preset
        assert int((cell/"complete").read_text()) == len(keys)
        configs[preset] = json.loads((cell/"config.json").read_text())
        assert configs[preset]["matcher"]["preset"] == preset
        for i,(key,truth) in enumerate(zip(keys,poses,strict=True)):
            obj = json.loads((cell/f"{i:04d}.json").read_text())
            assert (obj["i"],obj["key"],obj["preset"]) == (i,key.tolist(),preset)
            assert len(obj["rows"]) == len(expected) and {(r["trial"],r["method"]) for r in obj["rows"]} == expected
            for r in obj["rows"]:
                model = r["model"]
                if model is None:
                    translation, rotation = 90., 90.
                else:
                    m = np.array(model)
                    translation,rotation = compute_pose_error(m[:3],m[3],truth[:,:3],truth[:,3])
                rows.append(dict(scene=int(key[0]),frame1=int(key[2]),frame2=int(key[3]),i=i,preset=preset,
                    trial=r["trial"],method=r["method"],rotation=rotation,translation_axis=translation,
                    angle=max(translation,rotation),valid=model is not None,model=json.dumps(model),
                    match_ms=obj["match_ms"],initial_ms=r["initial_ms"],fit_ms=r["fit_ms"]))
    return pd.DataFrame(rows),configs


def report(a):
    df,cfg = collect(a.root,a.labels)
    reference = pd.read_csv(a.reference)
    assert np.isfinite(df.angle).all() and df.scene.nunique() == reference.scene.nunique() == 100
    out = a.output
    out.mkdir(parents=True,exist_ok=True)
    (out/"configs.json").write_text(json.dumps(cfg,indent=2)+"\n")
    df.to_csv(out/"trials.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    ids = ["scene","frame1","frame2","i","trial"]
    new = df.query('preset == "scannet1500" and method == "native"').set_index(ids).sort_index()
    old = reference.query('family == "romav2" and method == "all_native"').set_index(ids).sort_index()
    pd.testing.assert_index_equal(new.index,old.index)
    np.testing.assert_allclose(new.angle,old.angle,atol=1e-8,rtol=0)
    np.testing.assert_array_equal(new.valid,old.valid)
    scores,intervals,summary = {},{},[]
    weights = np.random.default_rng(248).multinomial(100,np.full(100,.01),size=5000)
    old = reference[reference.method.isin(("all_native","raw_central","student_central","patch2pix_central"))].copy()
    old["preset"] = "archived_"+old.family
    merged = pd.concat((df,old),ignore_index=True)
    for (preset,method),g in merged.groupby(["preset","method"]):
        assert len(g)==7500 and g.i.nunique()==1500 and not g.duplicated(ids).any()
        label = preset+"/"+method
        e,c = g.angle.to_numpy(),g.scene.to_numpy()
        aucs = np.array(pose_auc(e,THRESHOLDS))
        scores[label] = aucs
        intervals[label] = np.stack([bootstrap_auc(e,c,weights,k) for k in THRESHOLDS])
        for k,val in zip(THRESHOLDS,aucs,strict=True):
            np.testing.assert_allclose(bootstrap_auc(e,c,np.ones((1,100)),k),val,atol=1e-12,rtol=0)
        summary.append(dict(preset=preset,method=method,failed_trials=(~g.valid).sum(),
                    **dict(zip(("auc5","auc10","auc20"),aucs,strict=True)),
                    **{k:g[k].median() for k in ("match_ms","initial_ms","fit_ms")}))
    s = pd.DataFrame(summary)
    s.to_csv(out/"summary.csv",index=False)
    contrasts = []
    for preset in ("fast","turbo","scannet1500"):
        for method in ("cov","angular_cov"):
            name = preset+"/"+method
            for baseline in sorted({preset+"/"+v for v in ("identity","symmetric_identity","native","shuffle","cov")}
                    | {"fast/cov","scannet1500/cov","scannet1500/native","archived_affineloma/student_central",
                       "archived_affineloma/raw_central"}):
                if name == baseline:
                    continue
                for k,d,rep in zip(THRESHOLDS,scores[name]-scores[baseline],intervals[name]-intervals[baseline],strict=True):
                    lo,hi=np.quantile(rep,[.025,.975])
                    contrasts.append(dict(method=name,baseline=baseline,threshold=k,gain=d,lo=lo,hi=hi,paired_scenes=100))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    fig,ax=plt.subplots(figsize=(7.2,4.0),layout="constrained")
    order=["native","identity","shuffle","cov","angular_cov"]
    w=s[s.preset.isin(("fast","turbo","scannet1500"))].pivot(index="preset",columns="method",values="auc5")
    (100*w.loc[["turbo","fast","scannet1500"],order]).plot.bar(ax=ax,rot=0)
    ax.set(xlabel="RoMa v2 preset",ylabel="ScanNet-1500 pose AUC@5° (%)")
    ax.legend(fontsize=8,ncol=2)
    fig.savefig(out/"precision.png",dpi=160)
    print(s[["preset","method","auc5","auc10","auc20"]].round(4).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs/scannet-precision-solvers"))
    p.add_argument("--labels",type=Path,default=Path("data/scannet1500/test.npz"))
    p.add_argument("--reference",type=Path,default=Path("results/scannet1500_transfer/trials.csv.gz"))
    p.add_argument("--output",type=Path,default=Path("results/scannet_precision"))
    report(p.parse_args())
