"""Compare temporal and inertial readout priors with frozen TUM and Penn observations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import cv2
import h5py
import numpy as np

from openloris_office import digest, freeze
from penn_camera import GAPS, SEQUENCES, SENSORS
from penn_gyro_readout import read_pair
from rsvi_affine_tangent import row_value_grad
from rsvi_covariance import fit
from rsvi_solve import CENTER_NS, TumRS
from rsvi_two_frame import READOUT, bearings
from rsvi_visual import rotation_and_tracks

ROOT=Path("outputs/rs-temporal-prior")
MEANS=("neighbor","gyro")
SPECS=(("zero_010","zero",.01),("zero_075","zero",.075),
       *((s+"_"+n,s,v) for s in MEANS for n,v in (("fixed",0.),("010",.01),("075",.075))),
       *((s+"_shuffled_010",s+"_shuffled",.01) for s in MEANS))


def read(p):
    return json.loads(p.read_text())


def tum(seq,gap,cell):
    tag=f"seq{seq}/cam1/stride{gap}"
    data=Path(f"data/tum-rsvi/dataset-seq{seq}/mav0")
    imu_path=data/"imu0/data.csv"
    imu=np.loadtxt(imu_path,delimiter=",",usecols=(0,1,2,3))
    names=np.loadtxt(data/"cam1/data.csv",delimiter=",",dtype=str)
    ns=names[:,0].astype(np.int64)
    ds=TumRS("outputs/rsvi-fit-romav2/views/cam1",sequences=[seq],strides=[gap],max_pairs=100)
    folder=Path("outputs/rsvi-romav2")/tag
    initial=Path("outputs/rsvi-romav2-solver")/tag/"MSAC"
    k=ds.K_undist
    f=k.diagonal()[:2]
    aspect=np.array([ds.width,ds.height])/max(ds.width,ds.height)
    sources={}
    cache=cell.parent/"rates"
    cache.mkdir(parents=True,exist_ok=True)
    def local(stamp):
        i=int(np.searchsorted(ns,stamp))
        assert ns[i]==stamp
        p=cache/f"{i:06d}.json"
        if not p.exists():
            left,right=max(0,i-1),min(len(ns)-1,i+1)
            tic=perf_counter()
            ims=[ds._load_and_undistort(str(data/"cam1/data"/names[j,1])) for j in (left,right)]
            cv2.setRNGSeed(4700+i)
            omega,tr=rotation_and_tracks(ns[left],ns[right],*ims,k)
            ms=1000*(perf_counter()-tic)
            freeze(p,dict(stamp=stamp,pair=[left,right],times=[int(ns[left]),int(ns[right])],ms=ms,available=omega is not None,
                     optical=(omega if omega is not None else np.zeros(3)).tolist(),tracks=len(tr[1]) if tr is not None else 0))
        v=read(p)
        assert v["stamp"]==stamp
        return v
    jobs=[]
    with h5py.File(folder/"acs.h5") as store:
        cfg=json.loads(store.attrs["config"])
        base=read(initial/"config.json")
        assert store.attrs["complete"] and base["extractor"]==cfg
        sources=dict(matcher=cfg,initial=base,gyro=digest(imu_path),timestamps=digest(data/"cam1/data.csv"),
                     motion=digest(Path(rotation_and_tracks.__code__.co_filename)),readout=READOUT)
        for i,row in enumerate(ds.data):
            ids=[row["id1"],row["id2"]]
            stamps=[int(v.split("_")[1]) for v in ids]
            init=read(initial/f"{i:03d}-ac_rs_7direct.json")
            assert ids==cfg["pairs"][i] and stamps==[init["source_ns"],init["target_ns"]]
            m=np.array(init["model"])[:4] if init["valid"] else None
            entry=store["acs"][str(i)]
            assert ids==[entry.attrs[k] for k in ("id1","id2")]
            ac=entry[:]
            x,y=bearings(ac[:,:2]),bearings(ac[:,2:4])
            tau,grad=row_value_grad(x,y,k,ds.K_dist,ds.dist)
            diag=store["diagnostics"][str(i)]
            prec=np.stack([diag[t][:] for t in ("precision_a","precision_b")],axis=1).astype(float)
            cov=np.linalg.inv(prec)*aspect[:,None]*aspect[None,:]
            w=np.stack([np.interp(np.asarray(stamps)+CENTER_NS,imu[:,0],imu[:,j]) for j in (1,2,3)],axis=1)
            assert imu[0,0]<=min(stamps)+CENTER_NS<=max(stamps)+CENTER_NS<=imu[-1,0]
            near=[local(t) for t in stamps]
            means=dict(neighbor=READOUT*np.array([n["optical"] for n in near]),gyro=-READOUT*(w@ds.T_cam_imu[:3,:3].T))
            meta=dict(ids=ids,stamps=stamps,source=i,valid=m is not None,neighbor_valid=[n["available"] for n in near],
                      neighbor_ms=sum(n["ms"] for n in near))
            jobs.append((cell/f"{i:06d}.json",meta,m,(x,y,tau,grad,f,cov),means))
    return jobs,sources


def penn(sensor,seq,gap,cell):
    tag=Path(sensor)/seq
    visual=Path("outputs/penn-visual-readout")
    gyro=Path("outputs/penn-gyro-readout-v2")
    cfg=read(visual/"test"/tag/"config.json")
    sel=cfg["rates"]["selection"]
    durations=dict(neighbor=read(visual/"calibrate"/sensor/"selection.json")["best"]["neighbor"]/120,
                   gyro=read(gyro/"calibrate"/sensor/"selection.json")["row"][1]/120)
    jobs=[]
    for i in sel["anchors"]:
        m,obs,_,available,stamps=read_pair(sensor,seq,i,gap,with_gyro=False)
        file=f"{i:06d}_{gap:02d}.json"
        v=read(visual/"test"/tag/file)
        imu=read(gyro/"test"/tag/file)
        assert stamps==v["stamps"]==imu["stamps"] and v["pair"]==imu["frames"]==[i,i+gap]
        assert not available and imu["imu_covered"] and v["valid"]==(m is not None)
        xyz,axes,grad,_,f,cov=obs
        means=dict(neighbor=-durations["neighbor"]*np.array(v["neighbor_rates"]),gyro=-durations["gyro"]*np.array(imu["rates"]))
        meta=dict(ids=[i,i+gap],stamps=stamps,source=i,valid=m is not None,neighbor_valid=v["neighbor_valid"],
                  neighbor_ms=sum(q["remap_ms"]+q["rate_ms"] for q in v["times_ms"]))
        jobs.append((cell/f"{i:06d}.json",meta,m,(xyz[:,0],xyz[:,1],axes[...,1],grad[...,1,:],np.full(2,f),cov),means))
    return jobs,dict(visual=cfg,gyro=read(gyro/"test"/tag/"config.json"),durations=durations)


def solve(job):
    dst,meta,start,obs,means=job
    rows=[]
    means["zero"]=np.zeros((2,3))
    for name,key,scale in SPECS:
        tic=perf_counter()
        model,_,omega=fit(start,*obs,"angular",scale,means[key]) if start is not None else (None,None,None)
        rows.append(dict(method=name,ms=1000*(perf_counter()-tic),model=model.tolist() if model is not None else None,omega=omega))
    freeze(dst,dict(meta,means={k:v.tolist() for k,v in means.items()},rows=rows))


def run(a):
    if a.dataset=="tum":
        assert a.sensor=="cam1" and int(a.sequence) in range(1,11)
    else:assert a.sensor in SENSORS and a.sequence in SEQUENCES
    for gap in ((10,20) if a.dataset=="tum" else GAPS):
        cell=ROOT/a.dataset/a.sensor/a.sequence/f"gap{gap}"
        cell.mkdir(parents=True,exist_ok=True)
        if (cell/"complete").exists():continue
        jobs,cfg=tum(int(a.sequence),gap,cell) if a.dataset=="tum" else penn(a.sensor,a.sequence,gap,cell)
        freeze(cell/"config.json",dict(parent=cfg,specs=SPECS,source=digest(Path(__file__)),fit=digest(Path(fit.__code__.co_filename))))
        n=len(jobs)
        rng=np.random.default_rng(3517+gap)
        # A nonzero cyclic shift of a random ordering is a deterministic derangement.
        order=rng.permutation(n)
        other=dict(zip(order,np.roll(order,1),strict=True))
        for j,(_,meta,_,_,means) in enumerate(jobs):
            k=other[j]
            for s in MEANS:means[s+"_shuffled"]=jobs[k][-1][s]
            meta["shuffled_ids"]=jobs[k][1]["ids"]
        todo=[job for job in jobs if not job[0].exists()]
        if a.smoke:
            if todo:solve(todo[0])
            print(a.dataset,a.sensor,a.sequence,gap,"smoke",flush=True)
            return
        with ProcessPoolExecutor(5) as pool:
            for _ in pool.map(solve,todo):pass
        assert {int(p.stem) for p in cell.glob("[0-9]*.json")}=={j[1]["source"] for j in jobs}
        (cell/"complete").write_text(f"{n}\n")
        print(a.dataset,a.sensor,a.sequence,gap,n,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=("tum","penn"))
    p.add_argument("sensor")
    p.add_argument("sequence")
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
