"""Audit model selection, frame isolation and recording-level transfer of TUM adaptation."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tum import SPLITS

KEYS = ["sequence","source","target"]
BASES = ["disparity","synthetic","pixel_hull"]
METHODS = ["finetune","scratch","global"]


def hash_frames(cache, split):
    result = {}
    for seq in SPLITS[split]:
        paths = json.loads((cache/split/seq/"fingerprints.json").read_text())
        for pair in paths.values():
            for h in pair:
                if result.setdefault(h,seq) != seq:
                    raise ValueError(("Frame shared across recordings",seq))
    return result


def report(root, cache, out):
    out.mkdir(parents=True,exist_ok=True)
    cfg = json.loads((root/"config.json").read_text())
    curve = pd.read_csv(root/"curves.csv")
    curve.to_csv(out/"curves_5090.csv", index=False)
    saved = json.loads((root/"complete.json").read_text())["selected"]
    dev = pd.concat(pd.read_csv(cache/"dev"/seq/"pairs.csv") for seq in SPLITS["dev"])
    steps_per_epoch = (len(dev) + cfg["batch"] - 1) // cfg["batch"]
    selections = []
    frames = {s:hash_frames(cache,s) for s in SPLITS}
    if any(set(frames[a]) & set(frames[b]) for a,b in [("dev","test"),("dev","control"),("test","control")]):
        raise ValueError("Shared input frames between splits")
    if cfg["training_frames_sha"] != sha256(json.dumps(frames["dev"], sort_keys=True).encode()).hexdigest():
        raise ValueError("Training frame hash mismatch")
    for (family,seed), g in curve.groupby(["family","seed"]):
        path=root/f"{family}-{seed}"
        selection=json.loads((path/"selection.json").read_text())
        folds=g.query('holdout!="all"').pivot(index="epoch",columns="holdout",values="val_epe")
        if len(folds)!=30 or set(folds.columns)!=set(SPLITS["dev"]) or not np.isfinite(folds).all().all():
            raise ValueError(path)
        val=folds.mean(axis=1)
        ep=val.idxmin()
        final=g.query('holdout=="all"')
        if ep!=selection["epoch"] or len(final)!=ep or abs(val.min()-selection["validation_macro"])>1e-7:
            raise ValueError(selection)
        digest = sha256((path/"selected.pt").read_bytes()).hexdigest()
        if saved[f"{family}-{seed}"]!=digest:
            raise ValueError(path)
        selections.append(dict(family=family,seed=seed,epoch=ep,validation_macro=val.min(),
                               device_seconds=g.device_elapsed_ms.sum()/1000,
                               final_updates=len(final)*steps_per_epoch,checkpoint_sha=digest))
    pd.DataFrame(selections).to_csv(out/"selection.csv",index=False)
    (out/"config.json").write_text(json.dumps(dict(training=cfg,distinct_frames={s:len(v) for s,v in frames.items()}),indent=2)+"\n")
    stats=[]; evidence=[]; recs=[]
    for split,n in [("test",2313),("control",345)]:
        raw=pd.read_csv(root/(split+".csv"))
        if any(raw.groupby(KEYS)[k].nunique().ne(1).any() for k in BASES+["points"]):
            raise ValueError("Unpaired cached references")
        fitted=raw.pivot(index=KEYS,columns="method",values="epe").sort_index()
        exp={f"{m}-{s}" for m in METHODS for s in ["23","47","89","ensemble"]}
        if set(fitted.columns)!=exp or len(fitted)!=n or not np.isfinite(fitted).all().all():
            raise ValueError(split)
        common=pd.concat(pd.read_csv(cache/split/seq/"pairs.csv") for seq in SPLITS[split]).set_index(KEYS).sort_index()
        prev=raw.drop_duplicates(KEYS).set_index(KEYS).sort_index()
        np.testing.assert_allclose(common[BASES+["points"]], prev[BASES+["points"]],rtol=0,atol=1e-8)
        if not fitted.index.equals(common.index) or not prev.index.equals(common.index):
            raise ValueError(split)
        aux=pd.read_csv(f"results/tum_confirm_{split}/pair_predictions.csv.gz").query("gap==3")
        methods=["da3_sea_pnp","da3_large_1_1","camflow","sea_native_plane"]
        for m in methods:
            matched=aux[aux.method==m].set_index(KEYS).sort_index()
            if not matched.index.equals(common.index):
                raise ValueError((m,split))
            support=["source_time","target_time","points","visible_points"]
            np.testing.assert_allclose(matched[support],common[support], rtol=0,atol=1e-7)
            fitted[m]=matched.epe
        wide=common.join(fitted)
        evidence.append(wide.reset_index().assign(split=split))
        seq=wide[BASES+sorted(exp)+methods].groupby(level="sequence").mean()
        recs.append(seq.reset_index().assign(split=split))
        draw=np.random.default_rng(2309).integers(len(seq),size=(5000,len(seq)))
        for m in sorted(exp):
            bases=["disparity","synthetic"]
            if m=="finetune-ensemble":
                bases += ["scratch-ensemble","global-ensemble","da3_sea_pnp","camflow"]
            for b in bases:
                dif=(seq[m]-seq[b]).to_numpy()
                lo,hi=np.quantile(dif[draw].mean(1),[.025,.975])
                stats.append(dict(split=split,method=m,baseline=b,pairs=n,recordings=len(seq),
                                  epe=seq[m].mean(),base_epe=seq[b].mean(),change=dif.mean(),
                                  lo=lo,hi=hi,wins=(dif<0).sum()))
    s=pd.DataFrame(stats)
    s.to_csv(out/"contrasts.csv",index=False)
    e=pd.concat(evidence,ignore_index=True)
    e.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    rec=pd.concat(recs)
    rec.to_csv(out/"recordings.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(9.8,3.8),layout="constrained",gridspec_kw={"width_ratios":[1,1.35]})
    for fam in METHODS:
        c=curve[(curve.family==fam)&(curve.holdout!="all")].groupby(["seed","epoch"]).val_epe.mean().unstack("seed")
        axes[0].plot(c.index,c.mean(axis=1),label=fam)
        axes[0].fill_between(c.index,c.min(axis=1),c.max(axis=1),alpha=.15)
    axes[0].axhline(dev.groupby("sequence").disparity.mean().mean(),ls="--",lw=.8,color="black",label="disparity")
    axes[0].set(xlabel="Epoch",ylabel="Held-out development recording EPE (px)")
    axes[0].legend(frameon=False,fontsize=8)
    real=rec[rec.split=="test"].set_index("sequence").sort_index()
    for i,(m,label) in enumerate([("synthetic","Frozen synthetic"),("finetune-ensemble","Fine-tuned"),("scratch-ensemble","From scratch")]):
        axes[1].barh(np.arange(len(real))+(i-1)*.22,real[m]-real.disparity,height=.21,label=label)
    axes[1].axvline(0,color="black",lw=.7)
    axes[1].set(yticks=np.arange(len(real)),yticklabels=[r.replace("_"," ") for r in real.index],xlabel="Held-out change from disparity EPE (px)")
    axes[1].legend(fontsize=8,frameon=False)
    fig.savefig(out/"adaptation.png",dpi=170)
    print(s[s.method=="finetune-ensemble"].round(5).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs/tum-adapt-full"))
    p.add_argument("--cache",type=Path,default=Path("outputs/tum-disparity-cache"))
    p.add_argument("--output",type=Path,default=Path("results/tum_adapt"))
    a=p.parse_args()
    report(a.root,a.cache,a.output)
