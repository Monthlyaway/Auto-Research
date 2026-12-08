"""Test raw gyroscope row derotation and between-frame rotation on the frozen RoMa matches."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from rsvi_solve import CENTER_NS, TumRS, release, setup_view, truth_at, _load_mocap


class GyroTrajectory:
    def __init__(self, path, cam_from_imu):
        ts = np.loadtxt(path, delimiter=",", usecols=0, dtype=np.int64)
        omega = np.loadtxt(path, delimiter=",", usecols=(1,2,3))
        self.base = int(ts[0])
        self.time = (ts-self.base)*1e-9
        dt = np.diff(self.time)
        if np.any(dt<=0) or not np.isfinite(omega).all():
            raise ValueError(path)
        increment = Rotation.from_rotvec((omega[1:]+omega[:-1])*dt[:,None]*.5)
        attitude = Rotation.identity()
        orientations = [attitude.as_quat()]
        for step in increment:
            attitude = attitude*step
            orientations.append(attitude.as_quat())
        self.rot = Slerp(self.time,Rotation.from_quat(orientations))
        self.imu_from_cam = Rotation.from_matrix(cam_from_imu[:3,:3]).inv()

    def camera(self, time):
        return self.rot(time)*self.imu_from_cam


def corrected(acs, ds, cam, gyro, stamps, mode):
    rect, physical, center_r = [], [], []
    for j, stamp in enumerate(stamps):
        xy = acs[:,2*j:2*j+2]
        assert xy.shape[1]==2
        rays = np.column_stack([xy,np.ones(len(xy))])
        frame_t = (stamp-gyro.base)*1e-9
        middle = frame_t + (CENTER_NS*1e-9 if cam=="cam1" else 0)
        c = gyro.camera(middle)
        center_r.append(c)
        rect_y = xy[:,1]*ds.K_undist[1,1] + ds.K_undist[1,2]
        src_y = cv2.fisheye.distortPoints(xy[:,None,:].copy(),ds.K_dist,ds.dist)[:,0,1]
        rect.append(rect_y)
        physical.append(src_y)
        if mode=="raw" or cam=="cam0":
            q=xy
        else:
            y = rect_y if mode=="rect" else src_y
            sign = -1. if mode=="reverse" else 1.
            when = middle + sign*(y-511.5)*29.4737e-6
            rr = (c.inv()*gyro.camera(when)).apply(rays)
            if np.any(rr[:,2]<=0):
                raise ValueError("bearing behind reference camera")
            q = rr[:,:2]/rr[:,2:]
        if j==0:
            out=acs.copy()
        out[:,2*j:2*j+2]=q
    return out,(center_r[1].inv()*center_r[0]).as_matrix(),np.mean(np.abs(np.array(rect)-physical))


def fit_axis(acs, rot, k):
    n=len(acs)
    x=np.column_stack((acs[:,:2],np.ones(n)))
    y=np.column_stack((acs[:,2:4],np.ones(n)))
    u=x@rot.T
    normals=np.cross(u,y)
    rng=np.random.default_rng(912)
    pairs=rng.integers(n,size=(256,2))
    trial=np.cross(normals[pairs[:,0]],normals[pairs[:,1]])
    norm=np.linalg.norm(trial,axis=1)
    trial=trial[norm>1e-10]/norm[norm>1e-10,None]
    if len(trial)==0:
        return None,0
    def denominators(axes):
        line_b=np.cross(axes[:,None],u)
        line_a=np.cross(y,axes[:,None])@rot
        f=k.diagonal()[:2]
        return ((line_b[:,:,:2]/f)**2 + (line_a[:,:,:2]/f)**2).sum(2).clip(min=1e-18)
    def residuals(axes):
        return (axes@normals.T)**2/denominators(axes)
    errors=residuals(trial)
    t=trial[np.argmin(errors.clip(max=1.).sum(1))]
    for _ in range(3):
        den=denominators(t[None])[0]
        inside=(normals@t)**2<den
        if inside.sum()<2:
            return None,0
        m=normals[inside]/np.sqrt(den[inside,None])
        _,vec=np.linalg.eigh(m.T@m)
        t=vec[:,0]
    return t,int((residuals(t[None])[0]<1.).sum())


def run(a):
    folder=a.data/f"dataset-seq{a.sequence}"
    view=a.output/"views"/a.camera
    setup_view(a.data,view,a.camera,a.sequence)
    ds=TumRS(str(view),sequences=[a.sequence],strides=[a.stride],max_pairs=100)
    gyro=GyroTrajectory(folder/"mav0/imu0/data.csv",ds.T_cam_imu)
    mocap=_load_mocap(str(folder/"mav0/mocap0/data.csv"))
    settings=SimpleNamespace(sampler="PROSAC",scoring="MSAC",lo="NestedRANSAC",fo="LSQ",min_iterations=50,max_iterations=1000)
    path=a.cache/f"seq{a.sequence}"/a.camera/f"stride{a.stride}"/"acs.h5"
    out=a.output/f"seq{a.sequence}"/a.camera/f"stride{a.stride}"
    out.mkdir(parents=True,exist_ok=True)
    with h5py.File(path,"r") as f:
        assert f.attrs["complete"] and len(f["acs"])==len(ds)==100
        cfg=dict(extractor=json.loads(f.attrs["config"]),imu_sha=sha256((folder/"mav0/imu0/data.csv").read_bytes()).hexdigest(),
                 code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),row_us=29.4737,seed=912,
                 gyro_dt_max=float(np.diff(gyro.time).max()),smoke=a.smoke)
        meta=out/"config.json"
        if meta.exists() and json.loads(meta.read_text())!=cfg:
            raise ValueError(meta)
        meta.write_text(json.dumps(cfg,indent=2)+"\n")
        for i,d in enumerate(ds.data[:2] if a.smoke else ds.data):
            target=out/f"{i:03d}.csv"
            if target.is_file():
                continue
            entry=f["acs"][str(i)]
            ids=[d["id1"],d["id2"]]
            assert ids==[entry.attrs["id1"],entry.attrs["id2"]]
            ts=[int(v.split("_")[1]) for v in ids]
            truth={name:truth_at(ts,mocap,ds.T_cam_imu,offset) for name,offset in
                   [("release",0),("physical",CENTER_NS if a.camera=="cam1" else 0)]}
            original=entry[:]
            records=[]
            modes=("raw","row","rect","reverse") if a.camera=="cam1" else ("raw","row")
            for mode in modes:
                start=perf_counter()
                try:
                    acs,rot,row_diff=corrected(original,ds,a.camera,gyro,ts,mode)
                    reason=""
                except ValueError as exc:
                    reason=str(exc)
                    acs=None
                    row_diff=None
                prep=(perf_counter()-start)*1e3
                if acs is not None and a.camera=="cam0":
                    np.testing.assert_array_equal(original,acs)
                for solver in ("gs","known_rotation"):
                    if solver=="known_rotation" and mode not in ("raw","row"):
                        continue
                    if solver=="gs" and mode=="raw":
                        continue
                    tic=perf_counter()
                    R=t=None
                    n_in=0
                    if acs is not None:
                        if solver=="known_rotation":
                            t,n_in=fit_axis(acs,rot,ds.K_undist)
                            R=rot
                        else:
                            config=release.build_config(settings,1.)
                            _,R,t,_,ins=release.run_gs_5pt(acs,ds.K_undist,ds.K_undist,[ds.width,ds.height]*2,config)
                            n_in=len(ins)
                    solve_ms=(perf_counter()-tic)*1e3
                    ok=t is not None and R is not None and np.linalg.norm(t)>1e-12 and n_in >= (5 if solver=="gs" else 2)
                    row=dict(sequence=a.sequence,camera=a.camera,stride=a.stride,pair=i,source_ns=ts[0],target_ns=ts[1],
                             method=solver+"_"+mode,n_inliers=n_in,valid=ok,reason=reason,prep_ms=prep,solve_ms=solve_ms,
                             mean_row_diff=row_diff)
                    for name,value in truth.items():
                        ang=release.evaluate_R_t(value[0],value[1],R,t) if ok and value is not None else (180.,180.)
                        row[name+"_truth_available"]=value is not None
                        row[name+"_rotation"],row[name+"_translation_axis"]=ang
                    row["pose"]=json.dumps(np.vstack([R,t]).tolist()) if ok else ""
                    records.append(row)
            tmp=target.with_suffix(".partial")
            with tmp.open("w") as stream:
                writer=csv.DictWriter(stream,fieldnames=records[0].keys())
                writer.writeheader()
                writer.writerows(records)
            tmp.replace(target)
            if i%25==0:
                print(a.sequence,a.camera,a.stride,i,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--cache",type=Path,default=Path("outputs/rsvi-roma"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-gyro"))
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--camera",choices=["cam0","cam1"],required=True)
    p.add_argument("--stride",type=int,choices=[10,20],required=True)
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
