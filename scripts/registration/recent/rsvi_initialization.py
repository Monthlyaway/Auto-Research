"""Replay a frozen pose fit with a five-point start or a local pixel refinement."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import cv2
import h5py
import numpy as np

from rsvi_angular_modes import residual as sampson
from rsvi_solve import CENTER_NS, TumRS, release, setup_view, truth_at, _load_mocap
from rsvi_two_frame import bearings, refine


def patch_update(images, p, q):
    zero = np.zeros_like(q)
    if not len(q):
        return zero, np.zeros(0,dtype=bool)
    opts = dict(winSize=(21,21), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,30,.01))
    src, target = [z.astype(np.float32).reshape(-1,1,2) for z in (p,q)]
    forward, ok, err = cv2.calcOpticalFlowPyrLK(*images,src,target.copy(),**opts)
    back, ret, _ = cv2.calcOpticalFlowPyrLK(*images[::-1],forward,src.copy(),**opts)
    delta = forward[:,0].astype(float)-q
    keep = ok[:,0].astype(bool) & ret[:,0].astype(bool) & (err[:,0]<15)
    keep &= np.linalg.norm(back[:,0]-p,axis=1)<.35
    keep &= np.linalg.norm(delta,axis=1)<=5
    for im, pts in zip(images,(p,forward[:,0]),strict=True):
        keep &= ((pts>=0) & (pts<=np.array(im.shape[::-1])-1)).all(axis=1)
    zero[keep] = delta[keep]
    return zero, keep


def physical_rows(x,y,k_dist,dist):
    if len(x)==0:return np.empty((0,2))
    xy = [np.ascontiguousarray(z[:,:2,None].transpose(0,2,1)) for z in (x,y)]
    row = np.column_stack([cv2.fisheye.distortPoints(v,k_dist,dist)[:,0,1] for v in xy])
    return (row-511.5)/1024


def solve(job):
    info, acs, cfg, ds_params, truth, gyro, pose, dest = job
    k,k_dist,dist = ds_params
    xy=acs[:,:2]
    x=bearings(xy)
    target=acs[:,2:4]
    focal=k.diagonal()[:2]
    patch=cfg is not None
    aux={}
    if patch:
        imgpaths,maps=cfg
        tic=perf_counter()
        images=[cv2.remap(cv2.imread(path,cv2.IMREAD_GRAYSCALE),*maps,interpolation=cv2.INTER_LINEAR) for path in imgpaths]
        shift,keep=patch_update(images,xy*focal+k[:2,2],target*focal+k[:2,2])
        prepare_ms=(perf_counter()-tic)*1e3
        aux=dict(accepted=int(keep.sum()),mean_shift=float(np.linalg.norm(shift[keep],axis=1).mean()) if keep.any() else None)
        changes=[("polished",shift),("reversed",-shift)]
    else:
        prepare_ms=0.
        changes=[("gs",np.zeros_like(target))]
    rows=[]
    for kind,shift in changes:
        y=bearings(target+shift/focal)
        tau=physical_rows(x,y,k_dist,dist)
        if truth is not None and len(x) and gyro is not None:
            raw=bearings(target)
            aux[kind+"_gt_sampson_px"]=float(np.median(np.abs(sampson(truth[0],truth[1],gyro,x,y,tau,focal))))
            aux["original_gt_sampson_px"]=float(np.median(np.abs(sampson(truth[0],truth[1],gyro,x,raw,
                                                                  physical_rows(x,raw,k_dist,dist),focal))))
        modes=[("pose",np.zeros_like(tau))]
        if info["camera"]=="cam1": modes.append(("physical",tau))
        for name,times in modes:
            begin=perf_counter()
            model,details=refine(pose,x,y,times,k) if pose is not None else (None,{})
            ms=(perf_counter()-begin)*1e3
            valid=model is not None and np.isfinite(model).all() and np.linalg.norm(model[3])>1e-12
            angles=release.evaluate_R_t(truth[0],truth[1],model[:3],model[3]) if valid and truth is not None else (180.,180.)
            rows.append(dict(**info,method=kind+"_"+name,valid=bool(valid),truth_available=truth is not None,
                             rotation=angles[0],translation_axis=angles[1],model=model.tolist() if valid else None,
                             prepare_ms=prepare_ms,ms=ms,**details))
    payload=json.dumps(dict(fits=rows,diagnostic=aux),allow_nan=False)
    tmp=dest.with_suffix(".partial")
    tmp.write_text(payload+"\n")
    tmp.replace(dest)


# Rectification maps are constant for every pair in a camera. Keep them in the
# forked worker's address space so per-job arguments remain small.
_MAPS=None


def worker(job):
    args=list(job)
    if args[2] is not None: args[2]=(args[2],_MAPS)
    solve(args)


def run(a):
    global _MAPS
    seq=a.sequence
    sensor=a.data/f"dataset-seq{seq}/mav0"
    mocap=_load_mocap(str(sensor/"mocap0/data.csv"))
    for cam in ("cam1","cam0"):
        view=a.output/"views"/cam
        setup_view(a.data,view,cam,seq)
        for gap in (10,20):
            ds=TumRS(str(view),sequences=[seq],strides=[gap],max_pairs=100)
            tag=f"seq{seq}/{cam}/stride{gap}"
            folder=a.output/tag
            folder.mkdir(parents=True,exist_ok=True)
            with h5py.File(a.cache/tag/"acs.h5") as f:
                conf=json.loads(f.attrs["config"])
                cfg=dict(extractor=conf, code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
                         refine_sha=sha256(Path(refine.__code__.co_filename).read_bytes()).hexdigest(),
                         mode=a.mode,opencv=cv2.__version__,scipy=__import__("scipy").__version__,
                         host=__import__("socket").gethostname(),workers=a.workers)
                meta=folder/"config.json"
                if meta.exists() and json.loads(meta.read_text())!=cfg: raise ValueError(meta)
                meta.write_text(json.dumps(cfg,indent=2)+"\n")
                assert f.attrs["complete"] and len(f["acs"])==100
                jobs=[]
                for i,ids in enumerate(conf["pairs"][:1] if a.smoke else conf["pairs"]):
                    dest=folder/f"{i:03d}.json"
                    if dest.exists(): continue
                    initializer="gs_5pt" if a.mode=="gs" else "ac_rs_7direct"
                    raw=json.loads((a.solvers/tag/"MSAC"/f"{i:03d}-{initializer}.json").read_text())
                    entry=f["acs"][str(i)]
                    ts=[int(label.split("_")[1]) for label in ids]
                    assert ids==[entry.attrs["id1"],entry.attrs["id2"]] and ts==[raw["source_ns"],raw["target_ns"]]
                    patch_paths=None
                    gyro=None
                    if a.mode=="patch":
                        assert ids==[ds.data[i]["id1"],ds.data[i]["id2"]]
                        patch_paths=[str(ds.data[i][key]) for key in ("img_path1","img_path2")]
                        if cam=="cam1":
                            ref=json.loads((a.full/tag/f"{i:03d}.json").read_text())
                            gyro_row=next(v for v in ref if v["method"]=="gyro_rates")
                            assert ts==[gyro_row["source_ns"],gyro_row["target_ns"]]
                            if "omega" in gyro_row: gyro=np.array(gyro_row["omega"])
                        else:
                            gyro=np.zeros((2,3))
                    truth=truth_at(ts,mocap,ds.T_cam_imu,CENTER_NS if cam=="cam1" else 0.)
                    info=dict(sequence=seq,camera=cam,stride=gap,pair=i,source_ns=ts[0],target_ns=ts[1],
                              n_acs=len(entry),match_ms=raw["match_ms"],match_gpu=raw["gpu"],initial_solver_ms=raw["solver_ms"])
                    pose=np.asarray(raw["model"])[:4] if raw["valid"] else None
                    jobs.append((info,entry[:],patch_paths,(ds.K_undist,ds.K_dist,ds.dist),truth,gyro,pose,dest))
            _MAPS=(ds._map1,ds._map2)
            with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context("fork")) as pool:
                for n,_ in enumerate(pool.map(worker,jobs),1):
                    if n%25==0 or a.smoke: print(a.mode,tag,n,flush=True)
            if a.smoke:return


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["gs","patch"])
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--solvers",type=Path,required=True)
    p.add_argument("--full",type=Path)
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
