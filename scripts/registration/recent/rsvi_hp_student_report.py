"""Evaluate frozen native-coordinate predictions on the HPatches scoring chart."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import scenes, read_image, warp, corner_error
from evaluate import robust
from openloris_office import digest
from summarize import auc

AFF = Path("outputs/rsvi-hp-student-cache/outputs/matches/affine_loma_b_native/cuda")


def predict_methods(c, s):
    p, q = c["source"], c["target"]
    keep = c["lk_keep"]
    if keep.sum() < 12:
        keep = np.ones(len(p), bool)
        target = q
    else:
        target = q+c["lk_delta"]
    yield "nested500", p, q, 0., 0.
    yield "lk", p[keep], target[keep], c["lk_ms"], 0.
    fine = c["p2p"]
    yield "p2p_joint", fine[:, :2], fine[:, 2:], 0., c["p2p_ms"]
    good = c["p2p_prob"] > .5
    src, tgt = (fine[good,:2], fine[good,2:]) if good.sum() >= 12 else (p,q)
    yield "p2p_confident", src, tgt, 0., c["p2p_ms"]
    if s is None:
        return
    for key in ("source","target","idx","scale","cache_sha"):
        np.testing.assert_array_equal(c[key], s[key])
    names = sorted(k for k in s if k.startswith("seed") and not k.endswith("_ms"))
    assert len(names) == 3
    values = [s[name] for name in names]
    average = np.mean(values, axis=0)
    for name, pred in [*zip(names, values, strict=True), ("ensemble_both",average), ("ensemble_gate",average),
                       ("ensemble_correction",average)]:
        sel = np.ones(len(q),bool) if name == "ensemble_correction" else pred[:,2] >= .5
        target = q if name == "ensemble_gate" else q+pred[:,:2]
        if sel.sum() < 12:
            sel, target = np.ones(len(q),bool), q
        ms = s[name+"_ms"] if name in names else sum(float(s[k+"_ms"]) for k in names)
        yield name, p[sel], target[sel], 0., float(s["encode_ms"])+float(ms)


def score(scene, frame, args, cfg):
    filename = Path(scene.name)/f"{frame}.npz"
    shape, a = read_image(scene, 1)
    _, b = read_image(scene, frame)
    truth = b @ np.loadtxt(scene/f"H_1_{frame}") @ np.linalg.inv(a)
    records = []
    def evaluate(name, p, q, match_ms, match_device, cpu_ms=0., refine_ms=0., refine_device=""):
        start = perf_counter()
        fit = robust(p, q, 3.)
        fit_ms = (perf_counter()-start)*1000
        residual = np.linalg.norm(q-warp(p,truth), axis=1)
        records.append(dict(scene=scene.name,frame=frame,kind=scene.name[0],method=name,matches=len(p),
                    valid=fit is not None,corner_px=corner_error(fit,truth,shape.shape),
                    median_match_px=np.median(residual) if len(p) else np.nan,
                    within_1px=np.mean(residual<=1.) if len(p) else np.nan,match_ms=float(match_ms),
                    match_gpu=match_device,cpu_refine_ms=float(cpu_ms),refiner_ms=float(refine_ms),
                    refiner_device=refine_device,fit_ms=fit_ms,pipeline_ms=match_ms+cpu_ms+refine_ms+fit_ms))
    with np.load(AFF/filename) as cache, np.load(args.root/"controls"/args.split/filename) as control:
        assert str(control["cache_sha"]) == digest(AFF/filename)
        np.testing.assert_allclose(control["scale"], [a,b], rtol=0.,atol=1e-12)
        evaluate("affine_loma_all",cache["pts0"],cache["pts1"],cache["front_ms"],cfg["controls"]["affine"]["gpu"])
        student_path = args.root/"student"/args.split/filename
        student = np.load(student_path) if not args.controls_only else None
        try:
            for label,p,q,cpu,gpu in predict_methods(control,student):
                device = "" if gpu==0 else cfg["controls" if label.startswith("p2p") else "student"]["gpu"]
                evaluate(label,warp(p,a),warp(q,b),cache["front_ms"],cfg["controls"]["affine"]["gpu"],cpu,gpu,device)
        finally:
            if student is not None: student.close()
    for name in ("loma_b_native","romav2_precise_native"):
        with np.load(Path("outputs/matches")/name/"cuda"/filename) as cache:
            evaluate(name,cache["pts0"],cache["pts1"],cache["front_ms"],cfg[name]["gpu"])
    return records


def resampled_auc(err, index, k):
    # Vectorized version of registration/summarize.auc, including failed fits.
    sorted_err = np.sort(err[index].reshape(len(index), -1), axis=1)
    n = sorted_err.shape[1]
    count = (sorted_err < k).sum(axis=1)
    prev = np.column_stack((np.zeros(len(index)), sorted_err))
    clipped = np.minimum(prev, k)
    trapezoid = np.sum(np.diff(clipped,axis=1) * ((np.arange(n)+.5)/n) * (sorted_err<k), axis=1)
    return 100*(trapezoid + (k-prev[np.arange(len(index)),count])*count/n)/k


def report(a):
    stages = ["controls"] if a.controls_only else ["controls","student"]
    cfg = {}
    scene_list = scenes(a.split)
    for stage in stages:
        folder = a.root/stage/a.split
        assert int((folder/"complete").read_text()) == len(scene_list)*5
        cfg[stage] = json.loads((folder/"config.json").read_text())
    for name in ("loma_b_native","romav2_precise_native"):
        cfg[name] = json.loads((Path("outputs/matches")/name/"cuda/run.json").read_text())
    rows = [r for scene in scene_list for frame in range(2,7) for r in score(scene,frame,a,cfg)]
    d = pd.DataFrame(rows)
    assert not d.duplicated(["scene","frame","method"]).any()
    out = a.output
    out.mkdir(parents=True,exist_ok=True)
    d.to_csv(out/"pairs.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    (out/"configs.json").write_text(json.dumps(cfg, indent=2)+"\n")
    scores, contrasts = [], []
    for kind in ["all","i","v"]:
        sub = d if kind == "all" else d[d.kind==kind]
        grids = {m:part.pivot(index="scene",columns="frame",values="corner_px").sort_index()
                 for m,part in sub.groupby("method")}
        base = grids["nested500"]
        ix = np.random.default_rng(248).integers(len(base),size=(5000,len(base)))
        boot = {}
        for method,grid in grids.items():
            assert grid.index.equals(base.index) and grid.columns.tolist() == list(range(2,7))
            err = grid.to_numpy()
            assert not np.isnan(err).any()
            values = auc(err.ravel())
            boot[method] = resampled_auc(err,ix,1.)
            np.testing.assert_allclose(resampled_auc(err,np.arange(len(base))[None,:],1.)[0],values[0],atol=1e-9)
            part = sub[sub.method==method]
            scores.append(dict(kind=kind,method=method,scenes=len(err),pairs=err.size,
                       failures=int((~part.valid).sum()),auc1=values[0],auc3=values[1],auc5=values[2],
                       median_match_px=part.median_match_px.median(),median_points=part.matches.median()))
        for method in grids:
            for base_name in ["nested500","affine_loma_all","romav2_precise_native","p2p_joint","lk"]:
                if method==base_name: continue
                ci = np.quantile(boot[method]-boot[base_name],[.025,.975])
                change = auc(grids[method].to_numpy().ravel())[0]-auc(grids[base_name].to_numpy().ravel())[0]
                contrasts.append(dict(kind=kind,method=method,baseline=base_name,gain_auc1=change,lo=ci[0],hi=ci[1]))
    s=pd.DataFrame(scores)
    s.to_csv(out/"scores.csv",index=False)
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    d.groupby(["method","match_gpu","refiner_device"])[["match_ms","cpu_refine_ms","refiner_ms","fit_ms","pipeline_ms"]].median().to_csv(out/"timing.csv")
    display=["affine_loma_all","nested500","p2p_joint","lk","ensemble_both","romav2_precise_native"]
    plot=s[s.method.isin(display)&s.kind.isin(["i","v"])].pivot(index="method",columns="kind",values="auc1")
    ax=plot.rename(columns={"i":"Illumination","v":"Viewpoint"}).plot.barh(figsize=(6.4,3.7))
    ax.set(xlabel="HPatches corner AUC@1 px (%)",ylabel="")
    ax.figure.tight_layout()
    ax.figure.savefig(out/"corners.png",dpi=160)
    plt.close(ax.figure)
    print(s[s.kind=="all"][["method","auc1","auc3","auc5"]].round(2).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs/rsvi-hp-transfer"))
    p.add_argument("--split",required=True,choices=["dev","test"])
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--controls-only",action="store_true")
    cv2.setNumThreads(1)
    report(p.parse_args())
