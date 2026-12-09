"""Recompute benchmark AUCs from complete paired trials; keep thresholds and scoring populations explicit."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsvi_pose_report import auc as pose_auc
from summarize import auc as corner_auc

OUT = Path("results/stage4_frozen")
ZIP = dict(method="gzip",mtime=0)
CASES = ("raw","corrected","weight","both","shuffled")
POSE_THRESHOLDS = (5,10,20)


def pose_table(benchmark, folder):
    assert int((folder/"fit.complete").read_text()) == int((folder/"predict.complete").read_text()) == 1500
    archive = Path("results/stage3_megadepth")
    if benchmark == "megadepth":
        manifest = pd.read_csv(archive/"manifest.csv")
        keys = manifest[["stratum","pair","image1","image2"]].values.tolist()
        strata = manifest.stratum
    else:
        with np.load("data/scannet1500/test.npz") as z:
            keys = z["name"].tolist()
        strata = [str(key[0]) for key in keys]
    rows = []
    for i,(key,stratum) in enumerate(zip(keys,strata,strict=True)):
        obj = json.loads((folder/f"{i:04d}.json").read_text())
        assert obj["i"] == i and key == obj["key"]
        expected = {(name,t) for name in CASES for t in range(5)}
        assert len(obj["rows"]) == 25 and {(r["method"],r["trial"]) for r in obj["rows"]} == expected
        for r in obj["rows"]:
            assert np.isfinite([r["et"],r["er"]]).all() and (r["valid"] or r["et"]==r["er"]==90.)
            rows.append(dict(i=i,stratum=stratum,n=obj["n"],angle=max(r["et"],r["er"]),**r))
    trials = pd.DataFrame(rows)
    trials.to_csv(OUT/f"{benchmark}-trials.csv.gz",index=False,compression=ZIP)
    def collect(name,g):
        return dict(stratum=name,pairs=g.i.nunique(),trials=len(g),failures=int((~g.valid).sum()),
                    **{f"auc{k}":100*pose_auc(g.angle,k) for k in POSE_THRESHOLDS})
    scores = []
    for method,g in trials.groupby("method"):
        for name,part in [("all",g),*g.groupby("stratum")]:
            scores.append(dict(method=method,**collect(name,part)))
    scores = pd.DataFrame(scores)
    scores.to_csv(OUT/f"{benchmark}-scores.csv",index=False)
    main = scores[scores.stratum.eq("all")].drop(columns="stratum").copy()
    main["protocol"] = "AffineLoMa, same 500 proposals and fixed raw initial pose, central refit"
    if benchmark == "megadepth":
        old = pd.read_csv(archive/"scores.csv").query("stratum=='all'").copy()
        old["method"] = old.preset + "/" + old.method
        old["protocol"] = "released five-point pose, 1200px long side"
    else:
        old = pd.read_csv("results/scannet1500_transfer/summary.csv").rename(columns={"name":"method"})
        old["protocol"] = "archived native or respective refit, five permutations"
        dense = pd.read_csv("results/scannet_precision/summary.csv")
        dense = dense[dense.preset.isin(["scannet1500","fast","turbo"]) & dense.method.isin(["native","cov"])]
        dense = dense.rename(columns={"failed_trials":"failures"}).copy()
        dense["method"] = dense.preset+"/"+dense.method
        dense["protocol"] = "5000-point native start; cov fits 500 sampled observations"
        dense["pairs"],dense["trials"] = 1500,7500
        old = pd.concat([old,dense],ignore_index=True)
    old[["auc5","auc10","auc20"]] *= 100
    main = pd.concat([main,old[main.columns]],ignore_index=True)
    main.to_csv(OUT/f"{benchmark}-main.csv",index=False)
    print(benchmark,main.iloc[:5].round(3).to_string(index=False),flush=True)


def hp_table():
    folder = Path("outputs/stage4-hpatches-covariance")
    rows = []
    for split,count in (("dev",120),("test",420)):
        assert int((folder/split/"complete").read_text()) == count
        old = pd.read_csv(f"results/rsvi_hp_student_{split}/pairs.csv.gz")
        original = old[old.method.eq("nested500")].set_index(["scene","frame"]).sort_index()
        assert len(original)==count and original.index.is_unique
        for (scene,frame),r in original.iterrows():
            obj = json.loads((folder/split/scene/f"{frame}.json").read_text())
            assert (scene,frame,r.matches)==(obj["scene"],obj["frame"],obj["n"])
            base_error = np.inf if obj["start_corner_px"] is None else obj["start_corner_px"]
            np.testing.assert_allclose(base_error,r.corner_px,rtol=1e-9,atol=1e-8)
            assert [v["method"] for v in obj["rows"]]==list(CASES)
            for v in obj["rows"]:
                rows.append(dict(split=split,scene=scene,frame=frame,method=v["method"],n=r.matches,
                                 corner_px=v["corner_px"] if v["valid"] else np.inf))
        rows.extend(old.rename(columns={"matches":"n"}).assign(split=split)[["split","scene","frame","method","n","corner_px"]].to_dict("records"))
        for matcher in ("xfeat","lightglue"):
            suffix = "heldout" if split=="test" else "dev"
            native = pd.read_csv(f"results/{matcher}_cuda_{suffix}.csv").query("method=='base'").copy()
            assert native.set_index(["scene","frame"]).sort_index().index.equals(original.index)
            rows.extend(native.rename(columns={"matches":"n"}).assign(method=matcher,split=split)[
                ["split","scene","frame","method","n","corner_px"]].to_dict("records"))
    pairs = pd.DataFrame(rows)
    assert not pairs.duplicated(["scene","frame","method"]).any() and not pairs.corner_px.isna().any()
    pairs.to_csv(OUT/"hpatches-pairs.csv.gz",index=False,compression=ZIP)
    scores = []
    for split,part in [*pairs.groupby("split"),("all108",pairs)]:
        for method,g in part.groupby("method"):
            for kind,group in [("all",g),*g.groupby(g.scene.str[0])]:
                assert len(group)==5*group.scene.nunique()
                a,b,c = corner_auc(group.corner_px,(3,5,10))
                scores.append(dict(split=split,kind=kind,method=method,scenes=group.scene.nunique(),pairs=len(group),
                    failures=int(np.isinf(group.corner_px).sum()),median_points=group.n.median(),auc3=a,auc5=b,auc10=c))
    s=pd.DataFrame(scores)
    s.to_csv(OUT/"hpatches-main.csv",index=False)
    print(s.query("split=='test' and kind=='all'")[["method","auc3","auc5","auc10"]].round(3).to_string(index=False))


def plot():
    fig,axes = plt.subplots(1,3,figsize=(10,3.8),layout="constrained")
    labels = ["Parent","Coordinates","Covariance","Both","Shuffled"]
    for ax,benchmark in zip(axes,("megadepth","scannet","hpatches"),strict=True):
        s = pd.read_csv(OUT/f"{benchmark}-main.csv")
        if benchmark=="hpatches":
            s = s.query("split=='test' and kind=='all'")
        s = s.set_index("method").loc[list(CASES)]
        col = "auc3" if benchmark=="hpatches" else "auc5"
        gain = s[col]-s.loc["raw",col]
        ax.barh(labels,gain)
        ax.axvline(0,color="black",lw=.8)
        ax.invert_yaxis()
        ax.set_title(dict(megadepth="MegaDepth-1500",scannet="ScanNet-1500",hpatches="HPatches, 420 pairs")[benchmark])
        ax.set_xlabel(("Corner AUC@3 px" if benchmark=="hpatches" else "Pose AUC@5°")+" change (pp)")
    fig.savefig(OUT/"components.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    pose_table("megadepth",Path("outputs/stage3-mega-uncertainty"))
    pose_table("scannet",Path("outputs/stage4-scannet-covariance"))
    hp_table()
    plot()
