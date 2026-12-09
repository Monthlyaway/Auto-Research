"""Calibrate effective exposure direction/duration on A traversals, then estimate B poses with gyro."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import tarfile
from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from openloris_office import digest, freeze
from penn_camera import CENTER, GAPS, ROOT, SEQUENCES, SENSORS, SIZE, WH, camera_poses
from penn_precision_pose import camera
from rsvi_affine_tangent import gradients
from rsvi_angular_modes import pose_at
from rsvi_covariance import point_variance
from rsvi_two_frame import SCALES, bearings, robust_residual, tangent_basis

AXES = {"row":1, "column":0}
DURATIONS = (0,1,-1,2,-2,4,-4)  # units of 1/120 second
CACHE = Path("outputs/penn-gyro-readout-v2")


@lru_cache(maxsize=8)
def gyro(seq, sensor):
    archive = ROOT/"tango_bottom.tar"
    path = ROOT/"tango_bottom"/seq/"gyroscope.txt"
    if not path.is_file():
        with tarfile.open(archive,"r:") as tar:
            content=tar.extractfile(f"tango_bottom/{seq}/gyroscope.txt").read()
        tmp=path.with_suffix(".partial")
        tmp.write_bytes(content)
        tmp.replace(path)
    d = np.loadtxt(path)
    assert d.shape[1]==4 and (np.diff(d[:,0])>0).all() and np.isfinite(d).all()
    calibration = np.loadtxt(ROOT/"tools/misc/extrinsic_calibration.txt")
    entry, = calibration[calibration[:,0]==8]
    imu_from_body = Rotation.from_rotvec(entry[1:4]*entry[4]).as_matrix()
    quat = Rotation.from_matrix(imu_from_body).as_quat()
    assert abs(abs(quat@np.array([.9868684006,.0055677908,-.0257824140,-.1593581712]))-1)<1e-8
    camera_from_imu = camera(sensor).extrinsic[:3,:3]@imu_from_body.T
    return d[:,0], d[:,1:]@camera_from_imu.T


def gyro_audit(sensor, seq, selection):
    t,w = gyro(seq,sensor)
    dt = np.diff(t)
    attitude = Rotation.identity()
    poses = [attitude.as_quat()]
    for inc in Rotation.from_rotvec(.5*(w[1:]+w[:-1])*dt[:,None]):
        attitude = attitude*inc
        poses.append(attitude.as_quat())
    rotations = Slerp(t,Rotation.from_quat(poses))
    samples = np.array([[selection["times"][str(i+d)] for d in (0,15)] for i in selection["anchors"]])
    samples = samples[(samples.min(axis=1)>=t[0]) & (samples.max(axis=1)<=t[-1])]
    pred = rotations(samples[:,1]).inv()*rotations(samples[:,0])
    gt = [Rotation.from_matrix(camera_poses(seq,s,camera(sensor))[:,:3,:3]) for s in samples.T]
    ref = gt[1].inv()*gt[0]
    return dict(n=len(samples),max_imu_gap=float(dt.max()),median_imu_gap=float(np.median(dt)),
                relative_rotation_error_deg=np.degrees((ref.inv()*pred).magnitude()).tolist(),
                zero_motion_error_deg=np.degrees(ref.magnitude()).tolist())


def corrected(rays, tau, grad, w, focal):
    rot = Rotation.from_rotvec(-tau[:,None]*w)
    y = rot.apply(rays)
    d = rot.as_matrix()[:,:,:2]/focal
    d += np.cross(-w,y)[:,:,None]*grad[:,None,:]
    return y,d


def geometry(obs, axis, units, permuted=False):
    xy, axes, grads, rates, focal, cov = obs
    index = AXES[axis]
    times = axes[...,index]
    grad = grads[...,index,:]
    if permuted:
        perm=np.random.default_rng(811).permutation(len(times))
        times,grad=times[perm],grad[perm]
    parts=[corrected(xy[:,s],times[:,s],grad[:,s],-units/120*rates[s],focal) for s in (0,1)]
    return *parts[0],*parts[1],cov


def residual(r,t,x,dx,y,dy,cov):
    right=np.cross(t,x@r.T)
    left=np.cross(y,t)@r
    e=np.einsum("ni,ni->n",y,right)
    gx=np.einsum("ni,nij->nj",left,dx)
    gy=np.einsum("ni,nij->nj",right,dy)
    return e/np.sqrt(point_variance(gx,gy,cov))


def fit_fixed(start,data):
    basis=tangent_basis(start[3])
    def fun(v,cut):
        r,t=pose_at(v,start[:3],start[3],basis)
        return robust_residual(residual(r,t,*data)[:,None],cut)
    v=np.zeros(5)
    for cut in SCALES:
        v=least_squares(fun,v,args=(cut,),max_nfev=30,xtol=1e-6,ftol=1e-6,gtol=1e-6).x
    r,t=pose_at(v,start[:3],start[3],basis)
    return np.vstack((r,t))


def read_pair(sensor,seq,i,gap,*,with_gyro=True):
    tag=Path(sensor)/seq
    stem=f"{i:06d}_{gap:02d}"
    src=Path("outputs/penn-matches")/tag/(stem+".npz")
    aux=Path("outputs/penn-precision")/tag/(stem+".npz")
    base=json.loads((Path("outputs/penn-solvers")/tag/(stem+".json")).read_text())
    far,=[row for row in base["rows"] if row["method"]=="far"]
    cam=camera(sensor)
    with np.load(src) as p, np.load(aux) as a:
        assert str(a["parent_sha"])==digest(src)
        idx=a["idx"]
        np.testing.assert_array_equal(idx,p["idx"])
        assert base["frames"]==[i,i+gap]==p["frames"].tolist() and base["stamps"]==p["stamps"].tolist()
        pixels=np.stack([p[k][idx] for k in ("p","q")],axis=1).astype(float)
        cov=np.linalg.inv(a["precision"].astype(float))
        axes=p["rows"][idx]
    available=False
    rates=np.zeros((2,3))
    if with_gyro:
        time,omega=gyro(seq,sensor)
        available=np.min(base["stamps"])>=time[0] and np.max(base["stamps"])<=time[-1]
        if available:
            rates=np.column_stack([np.interp(base["stamps"],time,w) for w in omega.T])
    xyz=np.stack([bearings((v-CENTER)/cam.focal) for v in pixels.transpose(1,0,2)],axis=1)
    delta=np.eye(2)*.01
    grad=np.stack([(cam.project(pixels+d)-cam.project(pixels-d))/(.02*WH) for d in delta],axis=-1)
    tile=np.floor(pixels[:,0,:]/(SIZE/4)).astype(int).clip(0,3).sum(axis=1)%2
    start=np.array(far["model"]) if far["valid"] else None
    if start is not None:
        start[3]/=np.linalg.norm(start[3])
        _,gx,gy=gradients(start[:3],start[3],np.zeros((2,3)),xyz[:,0],xyz[:,1],axes[...,1],grad[...,1,:],np.full(2,cam.focal))
        ratio=np.median(point_variance(gx,gy,cov)/np.maximum((gx**2+gy**2).sum(1),1e-24))
        cov/=ratio
    return start,(xyz,axes,grad,rates,cam.focal,cov),tile,available,base["stamps"]


def work(job):
    sensor,seq,i,gap,stage,choices,dst=job
    start,obs,tile,available,stamps=read_pair(sensor,seq,i,gap)
    rows=[]
    for name,axis,units,shuffle in choices:
        tic=perf_counter()
        row=dict(name=name,axis=axis,units=units,shuffle=shuffle)
        if stage=="calibrate":
            loss=None
            if start is not None and available and (np.bincount(tile,minlength=2)>=8).all():
                data=geometry(obs,axis,units,shuffle)
                error=np.empty(len(tile))
                for hold in (0,1):
                    train=tile!=hold
                    pose=fit_fixed(start,[v[train] for v in data])
                    error[~train]=residual(pose[:3],pose[3],*[v[~train] for v in data])
                loss=float(np.log1p(error**2).mean())
            row["loss"]=loss
        else:
            model=fit_fixed(start,geometry(obs,axis,units if available else 0,shuffle)) if start is not None else None
            row["model"]=model.tolist() if model is not None else None
        rows.append(dict(row,ms=1000*(perf_counter()-tic)))
    tmp=dst.with_suffix(".partial")
    tmp.write_text(json.dumps(dict(sensor=sensor,sequence=seq,frames=[i,i+gap],stamps=stamps,valid=start is not None,
                                   imu_covered=bool(available),tile_support=np.bincount(tile,minlength=2).tolist(),rates=obs[3].tolist(),rows=rows),allow_nan=False)+"\n")
    tmp.replace(dst)


def select(sensor):
    curves={}
    for seq in ("as","af"):
        cell=CACHE/"calibrate"/sensor/seq
        assert int((cell/"complete").read_text())==96
        total={}
        for path in sorted(cell.glob("??????_15.json")):
            obj=json.loads(path.read_text())
            for row in obj["rows"]:
                if row["loss"] is not None:
                    total.setdefault(row["name"],[]).append(row["loss"])
        assert len(total)==13 and len(set(map(len,total.values())))==1
        curves[seq]={name:dict(mean=float(np.mean(values)),n=len(values)) for name,values in total.items()}
    costs={n:.5*(curves["as"][n]["mean"]+curves["af"][n]["mean"]) for n in curves["as"]}
    def choose(names):
        name=min(names,key=lambda n:(costs[n],abs(int(n.split("_")[1])),n))
        axis,units=name.split("_")
        return axis,int(units)
    result=dict(curves=curves,macro=costs,row=choose(n for n in costs if n.startswith("row_")),joint=choose(costs))
    freeze(CACHE/"calibrate"/sensor/"selection.json",result)
    return result


def run(a):
    tag=Path(a.sensor)/a.seq
    src=Path("outputs/penn-precision")/tag
    assert int((src/"complete").read_text())==288
    cfg=json.loads((src/"config.json").read_text())
    selected=cfg["parent"]["selection"]
    gyro(a.seq,a.sensor)
    dest=CACHE/a.stage/tag
    dest.mkdir(parents=True,exist_ok=True)
    if a.stage=="calibrate":
        assert a.seq in ("as","af")
        choices=[(f"{axis}_{u}",axis,u,False) for axis in AXES for u in DURATIONS if axis=="row" or u]
        gaps=(15,)
        freeze(dest/"gyro_audit.json",gyro_audit(a.sensor,a.seq,selected))
    else:
        choice=select(a.sensor)
        r=choice["row"]
        axis,u=choice["joint"]
        choices=[("central","row",0,False),("fixed_16ms","row",2,False),("calibrated_row",*r,False),
                 ("calibrated_axis",axis,u,False),("reversed",axis,-u,False),("shuffled",axis,u,True)]
        gaps=GAPS
    freeze(dest/"config.json",dict(source=digest(Path(__file__)),parent=cfg,
           gyro=digest(ROOT/"tango_bottom"/a.seq/"gyroscope.txt"),choices=choices,calibration=selected["body_to_camera"]))
    jobs=[]
    for i in selected["anchors"]:
        for gap in gaps:
            path=dest/f"{i:06d}_{gap:02d}.json"
            if not path.exists():jobs.append((a.sensor,a.seq,i,gap,a.stage,choices,path))
    with ProcessPoolExecutor(a.workers) as pool:
        for _ in pool.map(work,jobs[:1] if a.smoke else jobs):
            pass
    if not a.smoke:
        n=len(selected["anchors"])*len(gaps)
        assert len(list(dest.glob("??????_??.json")))==n
        (dest/"complete").write_text(f"{n}\n")
    print(a.stage,tag,"smoke" if a.smoke else "complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("calibrate","test"))
    p.add_argument("sensor",choices=SENSORS)
    p.add_argument("seq",choices=SEQUENCES)
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
