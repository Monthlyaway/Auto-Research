"""Select localization covariance checkpoints by validation pose and score the frozen test."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import torch

from openloris_office import digest, freeze
from rsvi_affine_tangent import row_value_grad
from rsvi_covariance import fit
from rsvi_gap_cheirality import decompose
from rsvi_pose_report import auc
from rsvi_solve import CENTER_NS, TumRS, _load_mocap, release, setup_view, truth_at
from rsvi_two_frame import bearings
from train_uncertainty import LocationScale, predict_covariance, ROOT, SEEDS

OUT = Path("outputs/stage3-uncertainty-pose")
INPUT = Path("outputs/rsvi-student-input")
EPOCHS = (5,10,15,20,25,30)


def specs(split,seed):
    if split=="validation":return [(seed,e) for e in EPOCHS]
    selection=json.loads((OUT/"selection.json").read_text())
    return [(s,selection[str(s)]) for s in SEEDS]


def label(s,e):
    return f"seed{s}-epoch{e:02d}"


def branch(split,seed):
    return OUT/(f"validation-{seed}" if split=="validation" else "test")


def load(split,seed):
    models,hashes={},{}
    for s,e in specs(split,seed):
        file=ROOT/f"seed{s}/epoch-{e:02d}.pt"
        state=torch.load(file,map_location="cpu",weights_only=False)
        assert state["config"]["train"]==[1,2,3] and len(state["curves"])==e
        net=LocationScale().to(device="cuda",memory_format=torch.channels_last).eval()
        net.load_state_dict(state["model"])
        name=label(s,e)
        models[name]=net
        hashes[name]=digest(file)
    return models,hashes


def predict(split,seed,seq,smoke):
    models,hashes=load(split,seed)
    for gap in (10,20):
        tag=f"seq{seq}/cam1/stride{gap}"
        dst=branch(split,seed)/tag
        dst.mkdir(parents=True,exist_ok=True)
        source=INPUT/tag
        cfg=json.loads((source/"config.json").read_text())
        assert int((source/"complete").read_text())==len(cfg["extractor"]["pairs"])==100
        freeze(dst/"predict.json",dict(checkpoints=hashes,inputs=digest(source/"config.json"),
               source=digest(Path(__file__)),gpu=torch.cuda.get_device_name()))
        for i,ids in enumerate(cfg["extractor"]["pairs"]):
            file=dst/f"{i:03d}.npz"
            if not file.exists():
                with np.load(source/f"{i:03d}.npz") as z:
                    assert z["ids"].tolist()==ids
                    a=torch.from_numpy(z["patches"]).cuda()
                    b=torch.from_numpy(z["jac"]).cuda()
                    xy=z["xy"]
                values=dict(ids=ids,xy=xy)
                for name,model in models.items():
                    torch.cuda.synchronize()
                    tic=perf_counter()
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        delta,cov=predict_covariance(model(a,b))
                    values[name]=torch.cat((delta,cov.reshape(-1,4)),1).cpu().numpy()
                    values[name+"_ms"]=1000*(perf_counter()-tic)
                    assert np.isfinite(values[name]).all() and (np.linalg.eigvalsh(values[name][:,2:].reshape(-1,2,2))>0).all()
                tmp=file.with_suffix(".partial")
                with tmp.open("wb") as stream:np.savez_compressed(stream,**values)
                tmp.replace(file)
            if smoke:return
        (dst/"predict.complete").write_text("100\n")


def solve(job):
    src,dst,names,ids,k,kd,dist,gt,split,seed,archive=job
    with np.load(src) as data:
        assert data["ids"].tolist()==ids
        xy=data["xy"]
        pred=[data[name] for name in names]
    p,q=np.split(xy,2,axis=1)
    cv2.setRNGSeed(seed)
    start=None
    if len(xy)>=5:
        e,mask=cv2.findEssentialMat(p,q,np.eye(3),method=cv2.RANSAC,prob=.99999,threshold=2/sum(k.diagonal()[:2]))
        start,*_=decompose(e,p,q,mask,1e9)
    cases={name:(v[:,:2],v[:,2:].reshape(-1,2,2)) for name,v in zip(names,pred,strict=True)}
    if split=="test":
        old=json.loads(archive.read_text())
        assert old["ids"]==ids
        ref=next(row["initial_model"] for row in old["rows"] if row["method"]=="raw")
        assert (start is None)==(ref is None)
        if ref is not None:np.testing.assert_allclose(start,ref,rtol=0,atol=1e-8)
        d=np.stack([val[0] for val in cases.values()])
        delta=d.mean(0)
        # Total covariance includes between-model center disagreement.
        dev=d-delta
        cov=np.mean([val[1] for val in cases.values()],0)+np.einsum("sni,snj->nij",dev,dev)/len(d)
        eye=np.broadcast_to(np.eye(2),cov.shape)
        zero=np.zeros_like(delta)
        cases.update(ensemble=(delta,cov),raw=(zero,eye),correction=(delta,eye),
                     covariance=(zero,cov),shuffled=(delta,cov[np.random.default_rng(seed+811).permutation(len(q))]))
    rows=[]
    for name,(delta,cov) in cases.items():
        tic=perf_counter()
        pose=None
        if start is not None and len(q)>=7:
            x,y=bearings(p),bearings(q+delta/k.diagonal()[:2])
            times,grad=row_value_grad(x,y,k,kd,dist)
            inputs=np.stack((np.zeros_like(cov),cov),1).astype(float)
            pose,*_=fit(start,x,y,times,grad,k.diagonal()[:2],inputs,"angular")
        ms=1000*(perf_counter()-tic)
        valid=pose is not None and np.isfinite(pose).all()
        r,t=release.evaluate_R_t(*gt[:2],pose[:3],pose[3]) if valid and gt is not None else (180.,180.)
        rows.append(dict(method=name,valid=bool(valid),rotation=r,translation_axis=t,angle=max(r,t),fit_ms=ms,
                         model=pose.tolist() if valid else None))
    tmp=dst.with_suffix(".partial")
    tmp.write_text(json.dumps(dict(ids=ids,truth=gt is not None,n=len(q),rows=rows),allow_nan=False)+"\n")
    tmp.replace(dst)


def evaluate(split,seed,seq,smoke,workers):
    view=OUT/"views/cam1"
    root=Path("data/tum-rsvi")
    setup_view(root,view,"cam1",seq)
    mocap=_load_mocap(str(root/f"dataset-seq{seq}/mav0/mocap0/data.csv"))
    names=[label(*v) for v in specs(split,seed)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for gap in (10,20):
            tag=f"seq{seq}/cam1/stride{gap}"
            folder=branch(split,seed)/tag
            ds=TumRS(str(view),sequences=[seq],strides=[gap],max_pairs=100)
            assert len(ds.data)==100
            jobs=[]
            for i,item in enumerate(ds.data[:1] if smoke else ds.data):
                ids=[item["id1"],item["id2"]]
                stamps=[int(s.split("_")[1]) for s in ids]
                dst=folder/f"{i:03d}.json"
                if dst.exists():continue
                gt=truth_at(stamps,mocap,ds.T_cam_imu,CENTER_NS)
                jobs.append((folder/f"{i:03d}.npz",dst,names,ids,ds.K_undist,ds.K_dist,ds.dist,gt,split,
                             912+seq*10000+gap*100+i,Path("outputs/rsvi-sparse-five")/tag/dst.name))
            for _ in pool.map(solve,jobs,chunksize=1):pass
            if smoke:return
            assert len([p for p in folder.glob("[0-9][0-9][0-9].json")])==100
            (folder/"fit.complete").write_text("100\n")
            print(split,seed,seq,gap,flush=True)


def select():
    curves=[]
    winners={}
    for seed in SEEDS:
        for seq in (4,5):
            for gap in (10,20):
                cell=branch("validation",seed)/f"seq{seq}/cam1/stride{gap}"
                assert (cell/"fit.complete").exists()
                errors={label(seed,e):[] for e in EPOCHS}
                for i in range(100):
                    entry=json.loads((cell/f"{i:03d}.json").read_text())
                    if entry["truth"]:
                        for row in entry["rows"]:errors[row["method"]].append(row["angle"])
                for e in EPOCHS:
                    err=errors[label(seed,e)]
                    curves.append(dict(seed=seed,epoch=e,seq=seq,gap=gap,n=len(err),auc5=auc(err,5)))
        scores=pd.DataFrame(curves).query("seed==@seed").groupby("epoch").auc5.mean()
        winners[str(seed)]=int(scores.idxmax())
    pd.DataFrame(curves).to_csv(OUT/"validation.csv",index=False)
    freeze(OUT/"selection.json",winners)
    print("selected",winners,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["predict","fit","select"])
    parser.add_argument("--split",choices=["validation","test"],default="validation")
    parser.add_argument("--sequence",type=int)
    parser.add_argument("--seed",type=int,choices=SEEDS)
    parser.add_argument("--workers",type=int,default=12)
    parser.add_argument("--smoke",action="store_true")
    a=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if a.action=="select":select()
    else:
        assert (a.split=="validation" and a.sequence in (4,5) and a.seed in SEEDS) or (a.split=="test" and a.sequence in range(6,11))
        with torch.inference_mode():
            if a.action=="predict":predict(a.split,a.seed,a.sequence,a.smoke)
            else:evaluate(a.split,a.seed,a.sequence,a.smoke,a.workers)
