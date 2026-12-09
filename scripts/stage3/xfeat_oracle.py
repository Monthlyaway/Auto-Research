"""Test the recoverable five-point pose gap using XFeat proposals on development only."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from openloris_office import digest, freeze
from rsvi_affine_tangent import row_value_grad
from rsvi_covariance import fit
from rsvi_gap_cheirality import decompose
from rsvi_pose_report import auc
from rsvi_solve import CENTER_NS, TumRS, _load_mocap, setup_view, truth_at, release
from rsvi_two_frame import bearings

ROOT=Path("outputs/stage3-xfeat")
OUT=Path("outputs/stage3-xfeat-oracle")


def solve(job):
    file,dst,seed,ids,truth,k,kd,dist=job
    with np.load(file) as z:
        assert z["ids"].tolist()==ids
        p,q,target,overlap=[z[key] for key in ("p","q","target","overlap")]
        ms=float(z["match_ms"])
    f=k.diagonal()[:2]
    normalize=lambda uv:(uv-k[:2,2])/f
    x,y=normalize(p),normalize(q)
    cv2.setRNGSeed(seed)
    pose=None
    if len(x)>=5:
        e,mask=cv2.findEssentialMat(x,y,np.eye(3),method=cv2.RANSAC,prob=.99999,threshold=2/sum(f))
        pose,*_=decompose(e,x,y,mask,1e9)
    keep=(np.linalg.norm(target-q,axis=1)<=5)&(overlap>=.5)
    ids_all=np.arange(len(p))
    good=np.flatnonzero(keep)
    # The gate and bounded update use identical point support.
    revised=np.where(keep[:,None],target,q)
    cases=dict(raw=(ids_all,q),local_update=(ids_all,revised),
               teacher_gate=(good,q),teacher_local=(good,target),
               count_control=(np.sort(np.random.default_rng(seed+655).choice(len(p),len(good),replace=False)),q))
    rows=[]
    for name,(selected,dest) in cases.items():
        if len(selected)<12:
            selected,dest=ids_all,q
        result=None
        if pose is not None and len(selected)>=7:
            a,b=bearings(x[selected]),bearings(normalize(dest[selected]))
            tau,grad=row_value_grad(a,b,k,kd,dist)
            eye=np.broadcast_to(np.eye(2),(len(a),2,2))
            result,*_=fit(pose,a,b,tau,grad,f,np.stack((np.zeros_like(eye),eye),1),"angular")
        valid=result is not None and np.isfinite(result).all()
        r,t=release.evaluate_R_t(*truth[:2],result[:3],result[3]) if valid and truth is not None else (180.,180.)
        rows.append(dict(method=name,n=len(selected),valid=bool(valid),angle=max(r,t),rotation=r,axis=t))
    freeze(dst,dict(ids=ids,truth=truth is not None,n=len(p),accepted=len(good),match_ms=ms,rows=rows))


def run():
    root=Path("data/tum-rsvi")
    out=OUT
    out.mkdir(parents=True,exist_ok=True)
    freeze(out/"config.json",dict(source=digest(Path(__file__)),data_code=digest(Path("scripts/stage3/xfeat_data.py")),
        recordings=[4,5],teacher="RoMa v2 precise, conditional gate overlap >= .5 and displacement <= 5 px",
        start="five point, same unmodified XFeat sample",fit="angular, zero source and identity target covariance"))
    records=[]
    for seq in (4,5):
        view=out/"views/cam1"
        setup_view(root,view,"cam1",seq)
        mocap=_load_mocap(str(root/f"dataset-seq{seq}/mav0/mocap0/data.csv"))
        for gap in (10,20):
            tag=f"seq{seq}/cam1/stride{gap}"
            cell=out/tag
            cell.mkdir(parents=True,exist_ok=True)
            assert int((ROOT/tag/"complete").read_text())==100
            ds=TumRS(str(view),sequences=[seq],strides=[gap],max_pairs=100)
            jobs=[]
            for i,item in enumerate(ds.data):
                ids=[item["id1"],item["id2"]]
                stamps=[int(v.split("_")[1]) for v in ids]
                truth=truth_at(stamps,mocap,ds.T_cam_imu,CENTER_NS)
                dest=cell/f"{i:03d}.json"
                if not dest.exists():
                    jobs.append((ROOT/tag/f"{i:03d}.npz",dest,912+seq*10000+gap*100+i,
                                 ids,truth,ds.K_undist,ds.K_dist,ds.dist))
            with ProcessPoolExecutor(10) as pool:
                for _ in pool.map(solve,jobs):pass
            for i in range(100):
                v=json.loads((cell/f"{i:03d}.json").read_text())
                if v["truth"]:
                    for row in v["rows"]:
                        records.append(dict(seq=seq,gap=gap,i=i,match_ms=v["match_ms"],**row))
            print(seq,gap,flush=True)
    frame=pd.DataFrame(records)
    frame.to_csv(out/"pairs.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    summary=[]
    for (seq,gap,method),g in frame.groupby(["seq","gap","method"]):
        summary.append(dict(seq=seq,gap=gap,method=method,pairs=len(g),median_points=g.n.median(),
                            **{f"auc{k}":auc(g.angle,k) for k in (5,10,20)}))
    s=pd.DataFrame(summary)
    s.to_csv(out/"validation.csv",index=False)
    print(s.groupby("method")[["auc5","auc10","auc20"]].mean().to_string(),flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    run()
