"""Validate and test learned local correlation on identical XFeat five-point starts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from openloris_office import digest,freeze
from rsvi_affine_tangent import row_value_grad
from rsvi_covariance import fit
from rsvi_gap_cheirality import decompose
from rsvi_pose_report import auc
from rsvi_solve import CENTER_NS,TumRS,setup_view,truth_at,_load_mocap,release
from rsvi_two_frame import bearings
from train_uncertainty import predict_covariance
from xfeat_student import LocalCorrelation,ROOT,TRAIN,SEEDS

OUT=Path("outputs/stage3-xfeat-pose")
EPOCHS=(5,10,15,20,25,30)


def branch(split,seed):
    return OUT/(f"validation-{seed}" if split=="validation" else "test")


def use_models(args):
    if args.split=="validation":
        specs=[(args.seed,e) for e in EPOCHS]
    else:
        selected=json.loads((OUT/"selection.json").read_text())
        specs=[(s,selected[str(s)]) for s in SEEDS]
    nets,hashes={},{}
    for s,e in specs:
        path=TRAIN/f"seed{s}/epoch-{e:02d}.pt"
        state=torch.load(path,map_location="cpu",weights_only=False)
        assert state["config"]["train"]==[1,2,3] and state["config"]["seed"]==s and len(state["curves"])==e
        m=LocalCorrelation().cuda().eval()
        m.load_state_dict(state["model"])
        name=f"seed{s}-epoch{e:02d}"
        nets[name]=m
        hashes[name]=digest(path)
    return nets,hashes


def predict(args):
    nets,hashes=use_models(args)
    for gap in (10,20):
        tag=f"seq{args.seq}/cam1/stride{gap}"
        src,dst=ROOT/tag,branch(args.split,args.seed)/tag
        dst.mkdir(parents=True,exist_ok=True)
        cfg=json.loads((src/"config.json").read_text())
        assert int((src/"complete").read_text())==100
        assert bool(cfg["teacher"])==(args.split=="validation")
        freeze(dst/"config.json",dict(checkpoints=hashes,cache=digest(src/"config.json"),code=digest(Path(__file__)),
                                     gpu=torch.cuda.get_device_name()))
        for i,ids in enumerate(cfg["pairs"]):
            file=dst/f"{i:03d}.npz"
            if file.exists():continue
            with np.load(src/file.name) as z:
                assert z["ids"].tolist()==ids
                patch=torch.from_numpy(z["patches"]).cuda()
                values=dict(ids=ids,p=z["p"],q=z["q"])
            for name,model in nets.items():
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    v,_=model(patch)
                    delta,cov=predict_covariance(v)
                values[name]=torch.cat((delta,cov.flatten(1),v[1].sigmoid()[:,None]),1).cpu().numpy()
                assert np.isfinite(values[name]).all()
            tmp=file.with_suffix(".partial")
            with tmp.open("wb") as output:np.savez_compressed(output,**values)
            tmp.replace(file)
        (dst/"predict.complete").write_text("100\n")


def solve(job):
    file,ids,names,k,kd,dist,truth,seed,test=job
    with np.load(file) as z:
        assert z["ids"].tolist()==ids
        p,q=z["p"],z["q"]
        predictions={n:z[n] for n in names}
    f=k.diagonal()[:2]
    x=(p-k[:2,2])/f
    y=(q-k[:2,2])/f
    start=None
    if len(x)>=5:
        cv2.setRNGSeed(seed)
        e,mask=cv2.findEssentialMat(x,y,np.eye(3),method=cv2.RANSAC,prob=.99999,threshold=2/sum(f))
        start,*_=decompose(e,x,y,mask,1e9)
    identity=np.tile(np.eye(2),(len(x),1,1))
    keep_all=np.ones(len(x),bool)
    zero=np.zeros_like(q)
    cases={name:(v[:,:2],v[:,2:6].reshape(-1,2,2),v[:,6]>=.5) for name,v in predictions.items()}
    if test:
        v=np.stack(list(predictions.values()))
        delta=v[:,:,:2].mean(0)
        centered=v[:,:,:2]-delta
        cov=v[:,:,2:6].mean(0).reshape(-1,2,2)+np.einsum("sni,snj->nij",centered,centered)/len(v)
        keep=v[:,:,6].mean(0)>=.5
        cases.update(ensemble=(delta,cov,keep),ungated=(delta,cov,keep_all),raw=(zero,identity,keep_all),
                     correction=(delta,identity,keep_all),gate=(zero,identity,keep),uniform=(delta,identity,keep))
    rows=[]
    for name,(delta,cov,keep) in cases.items():
        if keep.sum()<12:delta,cov,keep=zero,identity,keep_all
        m=None
        if start is not None and keep.sum()>=7:
            a,b=bearings(x[keep]),bearings(((q+delta-k[:2,2])/f)[keep])
            tau,grad=row_value_grad(a,b,k,kd,dist)
            c=cov[keep].astype(float)
            m,*_=fit(start,a,b,tau,grad,f,np.stack((np.zeros_like(c),c),1),"angular")
        valid=m is not None and np.isfinite(m).all()
        r,t=release.evaluate_R_t(*truth[:2],m[:3],m[3]) if valid and truth is not None else (180.,180.)
        rows.append(dict(method=name,n=int(keep.sum()),valid=bool(valid),model=m.tolist() if valid else None,
                         rotation=r,translation_axis=t,angle=max(r,t)))
    freeze(file.with_suffix(".json"),dict(ids=ids,truth=truth is not None,rows=rows))


def evaluate(args):
    dsroot=Path("data/tum-rsvi")
    view=OUT/"views/cam1"
    setup_view(dsroot,view,"cam1",args.seq)
    mocap=_load_mocap(str(dsroot/f"dataset-seq{args.seq}/mav0/mocap0/data.csv"))
    for gap in (10,20):
        folder=branch(args.split,args.seed)/f"seq{args.seq}/cam1/stride{gap}"
        assert int((folder/"predict.complete").read_text())==100
        names=sorted(json.loads((folder/"config.json").read_text())["checkpoints"])
        ds=TumRS(str(view),sequences=[args.seq],strides=[gap],max_pairs=100)
        jobs=[]
        for i,item in enumerate(ds.data):
            file=folder/f"{i:03d}.npz"
            if file.with_suffix(".json").exists():continue
            ids=[item["id1"],item["id2"]]
            truth=truth_at([int(s.split("_")[1]) for s in ids],mocap,ds.T_cam_imu,CENTER_NS)
            jobs.append((file,ids,names,ds.K_undist,ds.K_dist,ds.dist,truth,912+args.seq*10000+gap*100+i,args.split=="test"))
        with ProcessPoolExecutor(12) as pool:
            for _ in pool.map(solve,jobs):pass
        assert len(list(folder.glob("???.json")))==100
        (folder/"fit.complete").write_text("100\n")
        print(args.split,args.seed,args.seq,gap,flush=True)


def summarize(split):
    scores,rows=[],[]
    seeds=SEEDS if split=="validation" else (None,)
    seqs=(4,5) if split=="validation" else range(6,11)
    for seed in seeds:
        for seq in seqs:
            for gap in (10,20):
                folder=branch(split,seed)/f"seq{seq}/cam1/stride{gap}"
                assert int((folder/"fit.complete").read_text())==100
                for i in range(100):
                    entry=json.loads((folder/f"{i:03d}.json").read_text())
                    if entry["truth"]:
                        rows.extend(dict(seq=seq,gap=gap,i=i,ids=entry["ids"],**r) for r in entry["rows"])
    df=pd.DataFrame(rows)
    for (seq,gap,method),g in df.groupby(["seq","gap","method"]):
        scores.append(dict(seq=seq,gap=gap,method=method,n=len(g),failures=int((~g.valid).sum()),median_points=g.n.median(),
                           **{f"auc{k}":auc(g.angle,k) for k in (5,10,20)}))
    df.to_csv(OUT/f"{split}-pairs.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    s=pd.DataFrame(scores)
    s.to_csv(OUT/f"{split}.csv",index=False)
    mean=s.groupby("method").auc5.mean()
    if split=="validation":
        epochs={str(seed):int(mean[mean.index.str.startswith(f"seed{seed}-")].idxmax()[-2:]) for seed in SEEDS}
        freeze(OUT/"selection.json",epochs)
    print(mean.to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("predict","fit","summarize"))
    p.add_argument("--split",choices=("validation","test"),required=True)
    p.add_argument("--seq",type=int)
    p.add_argument("--seed",type=int,choices=SEEDS)
    a=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if a.stage=="summarize":summarize(a.split)
    else:
        assert (a.seq in (4,5) and a.split=="validation" and a.seed in SEEDS) or (a.seq in range(6,11) and a.split=="test")
        if a.stage=="fit":evaluate(a)
        else:
            with torch.inference_mode():predict(a)
