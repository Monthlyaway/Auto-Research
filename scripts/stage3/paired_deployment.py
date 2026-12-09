"""Pair fresh epoch-30 ensemble and RoMa v2 Fast wall times on the frozen deployment list."""
import csv
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import tempfile
from time import perf_counter

import cv2
import numpy as np
import scipy
import torch

from openloris_office import digest, freeze
from rsvi_affine_tangent import row_value_grad
from rsvi_covariance import fit
from rsvi_gap_cheirality import decompose
from rsvi_latency import match
from rsvi_loma import AffineLoMaB, LoMa
from rsvi_patch_data import encode_patches
from rsvi_romav2 import RoMaV2
from rsvi_solve import CENTER_NS, TumRS, _load_mocap, release, setup_view, truth_at
from rsvi_two_frame import bearings
from train_uncertainty import predict_covariance
from uncertainty_pose import load

MANIFEST = Path("results/stage3_paired_timing/manifest.csv")
OUT = Path("outputs/stage3-paired-timing")
METHODS = ("student", "fast")
STAGES = ("decode", "match", "refine_weight", "initial", "fit")


def timestamp():
    torch.cuda.synchronize()
    return perf_counter()


def student_targets(images, p, q, jac, nets):
    if not len(q):
        return np.empty((0,2)), np.empty((0,2,2))
    patch = torch.from_numpy(encode_patches(images,(p,q),jac)).cuda()
    affine = torch.from_numpy(jac.astype(np.float32)).cuda()
    loc, scales = [], []
    for net in nets.values():
        with torch.autocast("cuda",dtype=torch.bfloat16):
            delta,cov = predict_covariance(net(patch,affine))
        loc.append(delta.cpu().numpy())
        scales.append(cov.cpu().numpy())
    shifts = np.stack(loc)
    avg = shifts.mean(0)
    diff = shifts-avg
    cov = np.mean(scales,0) + np.einsum("sni,snj->nij",diff,diff)/len(nets)
    return avg,cov


def predict(method, ds, i, seed, models, tmp):
    item,k = ds.data[i],ds.K_undist
    f = k.diagonal()[:2]
    ticks = [timestamp()]
    images = [ds._load_and_undistort(item["img_path"+str(j)]) for j in (1,2)]
    ticks.append(timestamp())
    if method=="student":
        ac,p,q,jac = match("sparse",images,models,seed,tmp,k)
        raw_p,raw_q = ac[:,:2],ac[:,2:4]
        ticks.append(timestamp())
        jac = (ac[:,[6,9,7,10]].reshape(-1,2,2)*f[None,:,None]/f[None,None,:]).astype(np.float32)
        delta,cov = student_targets(images,p,q,jac,models["students"])
        target = raw_q + delta/f
    else:
        torch.manual_seed(seed)
        net = models["fast"]
        field = net.match(*[cv2.cvtColor(im,cv2.COLOR_GRAY2RGB) for im in images])
        samples,_,first,second = net.sample(field,500)
        h,w = images[0].shape
        p,q = [v.cpu().numpy() for v in net.to_pixel_coordinates(samples,h,w,h,w)]
        raw_p,raw_q = [(v-k[:2,2])/f for v in (p,q)]
        ticks.append(timestamp())
        assert not net.bidirectional and first.shape==second.shape==(500,2)
        precision = torch.stack((first,second),1).float().cpu().numpy().astype(float)
        aspect = np.asarray([w,h])/max(w,h)
        cov = np.linalg.inv(precision)*aspect[:,None]*aspect[None,:]
        target = raw_q
    covariances = np.stack((np.zeros_like(cov),cov),1).astype(float)
    ticks.append(timestamp())
    cv2.setRNGSeed(seed)
    start,cheiral,inliers = None,0,0
    if len(raw_p)>=5:
        essential,mask = cv2.findEssentialMat(raw_p,raw_q,np.eye(3),method=cv2.RANSAC,
                                              prob=.99999,threshold=2/sum(f))
        start,cheiral,_ = decompose(essential,raw_p,raw_q,mask,1e9)
        inliers = int(mask.sum()) if mask is not None else 0
    ticks.append(timestamp())
    pose = None
    if start is not None and len(target)>=7:
        x,y = bearings(raw_p),bearings(target)
        times,grad = row_value_grad(x,y,k,ds.K_dist,ds.dist)
        pose,*_ = fit(start,x,y,times,grad,f,covariances,"angular")
    ticks.append(timestamp())
    valid = pose is not None and np.isfinite(pose).all()
    return dict(method=method,valid=bool(valid),model=pose.tolist() if valid else None,
                initial_valid=start is not None,initial_inliers=inliers,cheiral=cheiral,n_input=len(raw_p),
                n_fit=len(target) if start is not None and len(target)>=7 else 0,
                wall_ms=1000*(ticks[-1]-ticks[0]),
                **dict(zip([s+"_ms" for s in STAGES],1000*np.diff(ticks),strict=True)))


def run():
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    torch.set_float32_matmul_precision("highest")
    nets,hashes = load("test",None)
    assert set(hashes)=={f"seed{s}-epoch30" for s in (47,89,131)}
    models = dict(students=nets,sparse=LoMa(AffineLoMaB()).eval(),fast=RoMaV2(RoMaV2.Cfg(setting="fast")).eval())
    with MANIFEST.open() as fh: manifest=list(csv.DictReader(fh))
    assert len(manifest)==100
    OUT.mkdir(parents=True,exist_ok=True)
    hub = Path("checkpoints/modern/hub/checkpoints")
    freeze(OUT/"config.json",dict(source=digest(Path(__file__)),manifest=digest(MANIFEST),weights=hashes,
           matcher_weights={name:digest(hub/name) for name in ("romav2.0.1.pt","affine_loma_B.pth","dad.pth")},
           implementations={fn.__qualname__:digest(Path(fn.__code__.co_filename)) for fn in
                            (match,encode_patches,predict_covariance,fit,decompose,row_value_grad,load,RoMaV2.match,LoMa.match)},
           host=socket.gethostname(),system=platform.platform(),python=platform.python_version(),
           cpu=next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")),
           affinity=sorted(os.sched_getaffinity(0)),gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
           gpu_driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],text=True).strip(),
           gpu_mib=torch.cuda.get_device_properties(0).total_memory//(1024**2),torch=str(torch.__version__),
           cv=cv2.__version__,numpy=np.__version__,scipy=scipy.__version__,torch_threads=torch.get_num_threads(),
           opencv_threads=cv2.getNumThreads(),thread_env={k:os.environ[k] for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")},
           solver="raw 5pt RANSAC p=.99999 threshold=2/(fx+fy); far cheirality 1e9; angular, zero source covariance",
           budget=500,order="5 Student-first and 5 Fast-first per recording/stride; seeded permutation",
           warmup="two passes per method on seq6/stride10 pair index 1, symmetric ABBA; excluded",
           boundary="fresh original file read and rectification through final pose, CUDA synchronized at every boundary; residents loaded once",
           sparse_input="release filename API with two lossless PNG encodes and reads included in match_ms",
           service="autoresearch-stage3-paired-timing-v1"))
    root,view = Path("data/tum-rsvi"),OUT/"views/cam1"
    with tempfile.TemporaryDirectory() as tmp:
        for seq in range(6,11):
            setup_view(root,view,"cam1",seq)
            mocap = _load_mocap(str(root/f"dataset-seq{seq}/mav0/mocap0/data.csv"))
            for gap in (10,20):
                ds = TumRS(str(view),sequences=[seq],strides=[gap],max_pairs=100)
                group = [r for r in manifest if int(r["sequence"])==seq and int(r["stride"])==gap]
                assert [int(r["pair"]) for r in group]==list(range(0,100,10)) and len(ds.data)==100
                base = 912+seq*10000+gap*100
                if seq==6 and gap==10:
                    for method in ("student","fast","fast","student"):
                        result=predict(method,ds,1,base+1,models,Path(tmp))
                        assert result["valid"]
                    print("warmup complete",flush=True)
                orders = np.random.default_rng(84483+seq*100+gap).permutation([0,1]*5)
                for entry,first in zip(group,orders,strict=True):
                    i = int(entry["pair"])
                    stamps = [int(entry[key]) for key in ("source_ns","target_ns")]
                    ids = [ds.data[i]["id1"],ds.data[i]["id2"]]
                    assert ids==[f"seq{seq}_{ns}" for ns in stamps] and entry["camera"]=="cam1"
                    dst = OUT/f"{seq}-{gap}-{i:03d}.json"
                    if dst.exists():continue
                    truth=truth_at(stamps,mocap,ds.T_cam_imu,CENTER_NS)
                    assert truth is not None
                    rows=[]
                    for pos,ind in enumerate((first,1-first)):
                        row=predict(METHODS[ind],ds,i,base+i,models,Path(tmp))
                        pose=np.array(row["model"]) if row["valid"] else None
                        r,t=release.evaluate_R_t(*truth[:2],pose[:3],pose[3]) if row["valid"] else (180.,180.)
                        rows.append(dict(row,order=pos,rotation=r,translation_axis=t,angle=max(r,t)))
                    freeze(dst,dict(sequence=seq,stride=gap,pair=i,source_ns=stamps[0],target_ns=stamps[1],rows=rows))
                print("measured",seq,gap,flush=True)
    assert len(list(OUT.glob("*-*-???.json")))==100
    (OUT/"complete").write_text("100\n")


if __name__=="__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with torch.inference_mode():run()
