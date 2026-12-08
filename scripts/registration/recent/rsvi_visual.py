"""Estimate row-induced bearing motion from a local neighborhood of RGB frames."""
import argparse
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from rsvi_solve import CENTER_NS,TumRS,release,setup_view,truth_at,_load_mocap
from tum_timing import tracks


def rotation_and_tracks(t0,t1,im0,im1,k):
    dt=(t1-t0)*1e-9
    obs=tracks(im0,im1)
    if obs is None or len(obs[0])<8:
        return None,None
    p,q=obs
    tree=cKDTree((p+q)*.5)
    velocity=(tree,(q-p)/dt)
    e,mask=cv2.findEssentialMat(p,q,k,method=cv2.USAC_MAGSAC,prob=.999,threshold=1.,maxIters=1000)
    if e is None or e.shape!=(3,3) or mask is None or mask.sum()<8:
        return None,velocity
    # The distance threshold in recoverPose's default overload is 50 baselines.
    # High-depth but finite landmarks can still determine rotation on short gaps.
    n,r,_,_,_=cv2.recoverPose(e,p,q,k,1e5,mask=mask.copy(),triangulatedPoints=None)
    if n<8:
        return None,velocity
    return Rotation.from_matrix(r).as_rotvec()/dt,velocity


def correct(acs,ds,cam,kind,omegas,flows,constant):
    out=acs.copy()
    if cam=="cam0":
        return out,False
    for j in range(2):
        xy=acs[:,2*j:2*j+2]
        sensor_y=cv2.fisheye.distortPoints(xy[:,None].copy(),ds.K_dist,ds.dist)[:,0,1]
        # Static scene bearings rotate by R_later_from_earlier. Move them
        # from the observation time to the middle-row time of the same frame.
        delta=(511.5-sensor_y)*29.4737e-6
        if kind=="image_velocity":
            if flows[j] is None: return acs,True
            k=ds.K_undist
            pt=xy*k.diagonal()[:2] + k[:2,2]
            tree,vel=flows[j]
            _,idx=tree.query(pt,k=min(12,len(vel)))
            median=np.median(vel[idx],axis=1)
            value=xy+delta[:,None]*median/k.diagonal()[:2]
        else:
            w=constant if kind=="two_frame" else omegas[j]
            if w is None: return acs,True
            if kind=="reverse": w=-w
            rot=Rotation.from_rotvec(delta[:,None]*w)
            q=rot.apply(np.column_stack((xy,np.ones(len(xy)))))
            if (q[:,2]<=0).any(): return acs,True
            value=q[:,:2]/q[:,2:]
        out[:,2*j:2*j+2]=value
    return out,False


def run(a):
    view=a.output/"views"/a.camera
    folder=a.data/f"dataset-seq{a.sequence}"
    setup_view(a.data,view,a.camera,a.sequence)
    ds=TumRS(str(view),sequences=[a.sequence],strides=[a.stride],max_pairs=100)
    mocap=_load_mocap(str(folder/"mav0/mocap0/data.csv"))
    cam_dir=folder/"mav0"/a.camera
    names=np.loadtxt(cam_dir/"data.csv",dtype=str,delimiter=",")
    stamps=names[:,0].astype(np.int64)
    indices={v:i for i,v in enumerate(stamps)}
    @lru_cache(256)
    def local(stamp):
        tic=perf_counter()
        i=indices[stamp]
        i0,i1=max(0,i-1),min(len(stamps)-1,i+1)
        images=[ds._load_and_undistort(str(cam_dir/"data"/names[k,1])) for k in (i0,i1)]
        vec,vel=rotation_and_tracks(stamps[i0],stamps[i1],*images,ds.K_undist)
        return vec,vel,(perf_counter()-tic)*1000,i0,i1

    options=SimpleNamespace(sampler="PROSAC",scoring="MSAC",lo="NestedRANSAC",fo="LSQ",min_iterations=50,max_iterations=1000)
    tag=f"seq{a.sequence}/{a.camera}/stride{a.stride}"
    dst=a.output/tag
    dst.mkdir(exist_ok=True,parents=True)
    with h5py.File(a.cache/tag/"acs.h5","r") as cache:
        assert cache.attrs["complete"] and len(cache["acs"])==100
        cfg=dict(seq=a.sequence,cam=a.camera,stride=a.stride,smoke=a.smoke,code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
                 extractor=json.loads(cache.attrs["config"]),klt="600, FB <0.35, error <15",velocity_neighbors=12,
                 pose="OpenCV USAC_MAGSAC 1px 1000; positive depth within 1e5 baselines; minimum 8",
                 opencv=cv2.__version__)
        meta=dst/"config.json"
        if meta.exists() and json.loads(meta.read_text())!=cfg: raise ValueError(meta)
        meta.write_text(json.dumps(cfg,indent=2)+"\n")
        for i,d in enumerate(ds.data[:2] if a.smoke else ds.data):
            result=dst/f"{i:03d}.csv"
            if result.is_file(): continue
            entry=cache["acs"][str(i)]
            assert [entry.attrs["id1"],entry.attrs["id2"]]==[d["id1"],d["id2"]]
            ts=[int(d[key].split("_")[1]) for key in ["id1","id2"]]
            info=[local(t) for t in ts]
            truth=truth_at(ts,mocap,ds.T_cam_imu,CENTER_NS if a.camera=="cam1" else 0.)
            raw=json.loads((a.solvers/tag/"MSAC"/f"{i:03d}-gs_5pt.json").read_text())
            assert ts==[raw["source_ns"],raw["target_ns"]]
            constant=Rotation.from_matrix(np.array(raw["model"])[:3]).as_rotvec()/((ts[1]-ts[0])*1e-9) if raw["valid"] else None
            data=entry[:]
            rows=[]
            for kind in ["neighbors","image_velocity","two_frame","reverse"] if a.camera=="cam1" else ["neighbors"]:
                begin=perf_counter()
                acs,fb=correct(data,ds,a.camera,kind,[v[0] for v in info],[v[1] for v in info],constant)
                c=release.build_config(options,1.)
                _,r,t,_,ins=release.run_gs_5pt(acs,ds.K_undist,ds.K_undist,[ds.width,ds.height]*2,c)
                ms=(perf_counter()-begin)*1000
                ok=t is not None and r is not None and len(ins)>=5
                ang=release.evaluate_R_t(truth[0],truth[1],r,t) if ok and truth else (180.,180.)
                extra=raw["solver_ms"] if kind=="two_frame" else sum(v[2] for v in info)
                rows.append(dict(sequence=a.sequence,camera=a.camera,stride=a.stride,pair=i,source_ns=ts[0],target_ns=ts[1],
                                 method=kind,source_prev=info[0][3],source_next=info[0][4],target_prev=info[1][3],target_next=info[1][4],
                                 unique_images=2 if kind=="two_frame" else len({indices[t] for t in ts}|{v[k] for v in info for k in [3,4]}),
                                 source_tracks=len(info[0][1][1]) if info[0][1] else 0,target_tracks=len(info[1][1][1]) if info[1][1] else 0,
                                 source_rate=np.linalg.norm(info[0][0]) if info[0][0] is not None else "",
                                 target_rate=np.linalg.norm(info[1][0]) if info[1][0] is not None else "",
                                 local_fallback=fb,valid=ok,truth_available=truth is not None,rotation=ang[0],translation_axis=ang[1],
                                 added_ms=extra,final_ms=ms,pose=json.dumps(np.vstack([r,t]).tolist()) if ok else ""))
            tmp=result.with_suffix(".partial")
            with tmp.open("w") as f:
                writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
            tmp.replace(result)
            if i%25==0: print(a.sequence,a.camera,a.stride,i,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--camera",choices=["cam0","cam1"],required=True)
    p.add_argument("--stride",type=int,required=True,choices=[10,20])
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--cache",type=Path,default=Path("outputs/rsvi-roma"))
    p.add_argument("--solvers",type=Path,default=Path("outputs/rsvi-solver"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-visual"))
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
