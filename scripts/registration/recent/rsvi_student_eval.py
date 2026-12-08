"""Select supervised patch checkpoints by recording-level pose and evaluate the ensemble."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest, sha256
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import torch

from rsvi_initialization import physical_rows
from rsvi_patch_student import PatchStudent
from rsvi_pose_report import auc
from rsvi_solve import CENTER_NS, TumRS, release, setup_view, truth_at, _load_mocap
from rsvi_two_frame import bearings, refine

SEEDS=(47,89,131)
EPOCHS=(5,10,15,20,25,30)


def load_models(a):
    if a.split=="validation":
        specs=[(a.seed,e) for e in EPOCHS]
    else:
        choice=json.loads((a.output/"selection.json").read_text())
        specs=[(s,choice["epochs"][str(s)]) for s in SEEDS]
    models,hashes=[],{}
    for seed,epoch in specs:
        path=a.train/f"seed{seed}/epoch-{epoch:02d}.pt"
        state=torch.load(path,map_location="cpu",weights_only=False)
        assert state["params"]["train_recordings"]==[1,2,3] and state["epoch"]==epoch and state["params"]["seed"]==seed
        net=PatchStudent().to(device="cuda",memory_format=torch.channels_last).eval()
        net.load_state_dict(state["model"])
        name=f"seed{seed}-epoch{epoch:02d}"
        with path.open("rb") as f:hashes[name]=file_digest(f,"sha256").hexdigest()
        models.append((name,net))
    return models,hashes


def folders(a,tag):
    branch=f"validation-seed{a.seed}" if a.split=="validation" else "test-ensemble"
    return a.output/branch/tag


def predict(a):
    models,hashes=load_models(a)
    seq=a.sequence
    for gap in (10,20):
        tag=f"seq{seq}/cam1/stride{gap}"
        source=a.input/tag
        out=folders(a,tag)
        out.mkdir(exist_ok=True,parents=True)
        cfg=json.loads((source/"config.json").read_text())
        meta=dict(features=cfg,checkpoints=hashes,source=sha256(Path(__file__).read_bytes()).hexdigest(),gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__),autocast="bf16",split=a.split)
        path=out/"predict-config.json"
        if path.exists() and json.loads(path.read_text())!=meta:raise ValueError(path)
        path.write_text(json.dumps(meta,indent=2)+"\n")
        for i,ids in enumerate(cfg["extractor"]["pairs"]):
            dest=out/f"{i:03d}.npz"
            if dest.exists():continue
            with np.load(source/f"{i:03d}.npz") as data:
                assert list(data["ids"])==ids
                patch=torch.from_numpy(data["patches"])
                jac=torch.from_numpy(data["jac"])
                result=dict(ids=ids,extract_ms=float(data["extract_ms"]))
            torch.cuda.synchronize()
            tic=perf_counter()
            patch,jac=patch.cuda(),jac.cuda()
            torch.cuda.synchronize()
            result["transfer_ms"]=1000*(perf_counter()-tic)
            for label,net in models:
                tic=perf_counter()
                if len(patch):
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        delta,logits=net(patch,jac)
                    result[label]=torch.cat((delta,torch.sigmoid(logits)[:,None]),dim=1).cpu().numpy()
                else:
                    result[label]=np.empty((0,3),dtype=np.float32)
                torch.cuda.synchronize()
                result[label+"_ms"]=(perf_counter()-tic)*1000
                assert np.isfinite(result[label]).all()
            tmp=dest.with_suffix(".partial")
            with tmp.open("wb") as f:np.savez_compressed(f,**result)
            tmp.replace(dest)
        (out/"predict.complete").write_text("100\n")
        print("predict",a.split,a.seed,tag,flush=True)


def fit_pair(job):
    info,cache,pred_file,labels,ensemble,k,kd,dist,truth,start,output=job
    with np.load(cache) as data,np.load(pred_file) as predicted:
        assert list(data["ids"])==list(predicted["ids"])==[f"seq{info['sequence']}_{info[key]}" for key in ("source_ns","target_ns")]
        ac=data["xy"]
        preds=[predicted[name] for name in labels]
        network_ms=[float(predicted[name+"_ms"]) for name in labels]
        feature_ms=float(predicted["extract_ms"])+float(predicted["transfer_ms"])
    fits=[(name,pred,"both",cost) for name,pred,cost in zip(labels,preds,network_ms,strict=True)]
    if ensemble:
        average=np.mean(preds,axis=0)
        fits.extend([("ensemble_"+name,average,name,sum(network_ms)) for name in ("both","gate","correction")])
    rows=[]
    for name,pred,variant,ms in fits:
        keep=pred[:,2]>=.5 if variant!="correction" else np.ones(len(ac),bool)
        fallback=bool(keep.sum()<12)
        update=variant!="gate" and not fallback
        chosen=np.ones(len(ac),bool) if fallback else keep
        x=bearings(ac[chosen,:2])
        target=ac[chosen,2:]+(pred[chosen,:2]/k.diagonal()[:2] if update else 0.)
        y=bearings(target)
        tic=perf_counter()
        tau=physical_rows(x,y,kd,dist)
        model,details=refine(start,x,y,tau,k) if start is not None and len(x)>=7 else (None,{})
        fit_ms=(perf_counter()-tic)*1000
        ok=model is not None and np.isfinite(model).all()
        angle=release.evaluate_R_t(truth[0],truth[1],model[:3],model[3]) if ok and truth is not None else (180.,180.)
        rows.append(dict(**info,method=name,truth_available=truth is not None,valid=bool(ok),rotation=angle[0],
            translation_axis=angle[1],n_acs=len(x),n_original=len(ac),predicted_n=int(keep.sum()),fallback=fallback,
            fit_ms=fit_ms,network_ms=ms,feature_ms=feature_ms,model=model.tolist() if ok else None,**details))
    tmp=output.with_suffix(".partial")
    tmp.write_text(json.dumps(rows,allow_nan=False)+"\n")
    tmp.replace(output)


def evaluate(a):
    seq=a.sequence
    data=Path("data/tum-rsvi")
    view=a.output/"views/cam1"
    setup_view(data,view,"cam1",seq)
    mocap=_load_mocap(str(data/f"dataset-seq{seq}/mav0/mocap0/data.csv"))
    for gap in (10,20):
        tag=f"seq{seq}/cam1/stride{gap}"
        out=folders(a,tag)
        cfg=json.loads((out/"predict-config.json").read_text())
        assert (out/"predict.complete").exists()
        ds=TumRS(str(view),sequences=[seq],strides=[gap],max_pairs=100)
        jobs=[]
        for i,ids in enumerate(cfg["features"]["extractor"]["pairs"]):
            dest=out/f"{i:03d}.json"
            if dest.exists():continue
            ts=[int(z.split("_")[1]) for z in ids]
            ref=json.loads((Path("outputs/rsvi-loma-solver")/tag/"MSAC"/f"{i:03d}-ac_rs_7direct.json").read_text())
            assert ts==[ref["source_ns"],ref["target_ns"]]
            truth=truth_at(ts,mocap,ds.T_cam_imu,CENTER_NS)
            info=dict(sequence=seq,camera="cam1",stride=gap,pair=i,source_ns=ts[0],target_ns=ts[1],
                      match_gpu=ref["gpu"],match_ms=ref["match_ms"],initial_solver_ms=ref["solver_ms"],student_gpu=cfg["gpu"])
            start=np.array(ref["model"])[:4] if ref["valid"] else None
            jobs.append((info,a.input/tag/f"{i:03d}.npz",out/f"{i:03d}.npz",list(cfg["checkpoints"]),
                        a.split=="test",ds.K_undist,ds.K_dist,ds.dist,truth,start,dest))
        with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context("fork")) as pool:
            for index,_ in enumerate(pool.map(fit_pair,jobs),1):
                if index%25==0:print("fit",tag,index,flush=True)
        (out/"fit.complete").write_text("100\n")


def select(a):
    rows=[]
    for seed in SEEDS:
        for seq in (4,5):
            for gap in (10,20):
                folder=a.output/f"validation-seed{seed}/seq{seq}/cam1/stride{gap}"
                assert (folder/"fit.complete").exists()
                cell=[]
                for i in range(100):
                    preds=json.loads((folder/f"{i:03d}.json").read_text())
                    assert len({r["method"] for r in preds})==len(EPOCHS) and all(r["pair"]==i for r in preds)
                    cell.extend(r for r in preds if r["truth_available"])
                d=pd.DataFrame(cell)
                d["angle"]=d[["rotation","translation_axis"]].max(axis=1)
                for epoch in EPOCHS:
                    v=d[d.method==f"seed{seed}-epoch{epoch:02d}"]
                    assert len(v)==d.pair.nunique()
                    rows.append(dict(seed=seed,epoch=epoch,sequence=seq,stride=gap,auc5=auc(v.angle,5),pairs=len(v)))
    df=pd.DataFrame(rows)
    df.to_csv(a.output/"validation_scores.csv",index=False)
    chosen={}
    scores={}
    for seed,part in df.groupby("seed"):
        values=part.groupby("epoch").auc5.mean()
        winner=int(values.idxmax())
        chosen[str(seed)]=winner
        scores[str(seed)]=values.to_dict()
    cfg=dict(epochs=chosen,auc5=scores,training=[1,2,3],validation=[4,5],test=[6,7,8,9,10])
    dest=a.output/"selection.json"
    payload=json.dumps(cfg,sort_keys=True,indent=2)+"\n"
    if dest.exists() and dest.read_text()!=payload:raise ValueError(dest)
    tmp=dest.with_suffix(".partial")
    tmp.write_text(payload)
    tmp.replace(dest)
    print("selected",chosen,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["predict","fit","select"])
    p.add_argument("--split",choices=["validation","test"],default="validation")
    p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--sequence",type=int)
    p.add_argument("--train",type=Path,default=Path("outputs/rsvi-student-train"))
    p.add_argument("--input",type=Path,default=Path("outputs/rsvi-student-input"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-student-eval"))
    p.add_argument("--workers",default=4,type=int)
    a=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if a.stage=="select":select(a)
    else:
        assert (a.split=="validation" and a.seed in SEEDS and a.sequence in (4,5)) or (a.split=="test" and 6<=a.sequence<=10)
        if a.stage=="predict":
            with torch.inference_mode():predict(a)
        else:evaluate(a)
