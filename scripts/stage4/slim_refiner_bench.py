"""Evaluate the independently selected real-data checkpoint against its identical frozen parent."""
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from common import scenes, read_image, corner_error
from covariance import refit
from evaluate import robust
from mega_pose import Mega1500, compute_pose_error, compute_relative_pose, estimate_pose_cv2_ransac
from mega_uncertainty import central
from openloris_office import digest, freeze
from rsvi_patch_data import encode_patches
from rsvi_pose_report import auc
from slim_refiner import OUT as TRAIN, LocationScale, GrayLoMa, predict, predict_covariance, wait_for
from loma import AffineLoMaB
from summarize import auc as corner_auc

OUT=Path("outputs/stage4-real-refiner-bench")
METHODS=("parent","coords","weight","both","shuffled")


def jobs(bench):
    if bench=="hpatches":
        for split in ("dev","test"):
            for scene in scenes(split):
                for f in range(2,7):
                    yield (split,scene.name,f),[scene/"1.ppm",scene/f"{f}.ppm"],None,np.loadtxt(scene/f"H_1_{f}")
    elif bench=="megadepth":
        root=Path("data/megadepth")
        data=Mega1500(str(root))
        for name,scene in zip(data.scene_names,data.scenes,strict=True):
            for j,row in enumerate(scene["pair_infos"]):
                a,b=row[0]
                poses=[scene["poses"][i] for i in (a,b)]
                gt=compute_relative_pose(poses[0][:3,:3],poses[0][:3,3],poses[1][:3,:3],poses[1][:3,3])
                yield (name,j),[root/scene["image_paths"][i] for i in (a,b)],[scene["intrinsics"][i] for i in (a,b)],gt
    else:
        root=Path("data/scannet1500")
        with np.load(root/"test.npz") as z:
            for key,T in zip(z["name"],z["rel_pose"],strict=True):
                scene,sub,a,b=map(int,key)
                base=root/"scans_test"/f"scene{scene:04d}_{sub:02d}"
                K=np.loadtxt(base/"intrinsic/intrinsic_color.txt")[:3,:3]
                T=T.reshape(3,4)
                yield key.tolist(),[base/"color"/f"{i}.jpg" for i in (a,b)],[K,K],(T[:3,:3],T[:3,3])


def inputs(bench,files):
    canvases,shapes,transforms=[],[],[]
    for path in files:
        if bench=="hpatches":
            im,S=read_image(path.parent,int(path.stem))
            transform=np.eye(3)
        else:
            orig=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
            h,w=orig.shape
            scale=1024/max(h,w)
            wh=(round(w*scale),round(h*scale))
            im=cv2.resize(orig,wh)
            s=1200/max(h,w) if bench=="megadepth" else 480/min(h,w)
            transform=np.diag([s*w/wh[0],s*h/wh[1],1.])
            S=np.diag([s,s,1.])
        transforms.append((transform,S))
        shapes.append(im.shape)
        if bench!="hpatches":
            im=cv2.copyMakeBorder(im,0,1024-im.shape[0],0,1024-im.shape[1],cv2.BORDER_CONSTANT,value=0)
        canvases.append(im)
    return canvases,shapes,transforms


@torch.inference_mode()
def forward(parent,net,bench,files,seed,use_net,budget):
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    tic=perf_counter()
    ims,shapes,transforms=inputs(bench,files)
    torch.cuda.synchronize()
    t1=perf_counter()
    p,q,j=parent.match(*ims,return_affine=True)
    mask=np.isfinite(j).all((1,2))
    for pts,hw in zip((p,q),shapes,strict=True):
        mask&=((pts>=0)&(pts<hw[::-1])).all(1)
    choices=np.flatnonzero(mask)
    ids=np.sort(np.random.default_rng(seed+557).choice(choices,min(budget,len(choices)),replace=False))
    p,q,j=[v[ids].astype(np.float32) for v in (p,q,j)]
    torch.cuda.synchronize()
    t2=perf_counter()
    delta=np.zeros_like(q)
    cov=np.broadcast_to(np.eye(2),(len(q),2,2)).copy()
    if use_net and len(p):
        patches=np.concatenate([encode_patches(ims,(p[k:k+256],q[k:k+256]),j[k:k+256]) for k in range(0,len(p),256)])
        delta,cov=predict_covariance(predict(net,dict(patch=torch.from_numpy(patches).cuda(),jac=torch.from_numpy(j).cuda())))
        delta,cov=delta.cpu().numpy(),cov.cpu().numpy().astype(float)
    torch.cuda.synchronize()
    t3=perf_counter()
    a,b=[m[0][:2,:2] for m in transforms]
    return (p@a.T,q@b.T,delta@b.T,b@cov@b.T),shapes,[m[1] for m in transforms],dict(
            read_ms=1000*(t1-tic),match_ms=1000*(t2-t1),refiner_ms=1000*(t3-t2))


def solve(bench,values,shapes,transforms,ks,gt,seed,method,trial):
    p,q,delta,cov=values
    identity=np.broadcast_to(np.eye(2),cov.shape)
    valid=method in ("both","weight","shuffled")
    weight=cov if valid else identity
    revised=q+delta if method in ("both","coords","shuffled") else q
    if method=="shuffled":
        weight=weight[np.random.default_rng(seed+811).permutation(len(q))]
    if bench=="hpatches":
        start=robust(p,q,3.)
        h=refit(p,revised,np.zeros_like(weight),weight,start,shapes[0],"full" if valid else "uniform") if start is not None else None
        e=corner_error(h,transforms[1]@gt@np.linalg.inv(transforms[0]),shapes[0])
        return float(e) if np.isfinite(e) else None
    cameras=[s@k for s,k in zip(transforms,ks,strict=True)]
    order=np.random.RandomState(seed+4001+trial).permutation(len(p))
    cv2.setRNGSeed(seed+trial)
    th=.5/sum(np.abs(k[:2,:2]).mean() for k in cameras)
    try:
        init=estimate_pose_cv2_ransac(p[order],q[order],*cameras,th)
    except (cv2.error,AssertionError):
        init=None
    if init is None or len(q)<7:
        return None
    kinv=[np.linalg.inv(k[:2,:2]) for k in cameras]
    rays=[np.column_stack(((pts-k[:2,2])@inv.T,np.ones(len(pts))))
          for pts,k,inv in zip((p,revised),cameras,kinv,strict=True)]
    R,t=central((init[0],init[1][:,0]),*rays,kinv,weight)
    e=max(compute_pose_error(*gt,R,t))
    return float(e) if np.isfinite(e) else None


def compare(bench,net,parent,selection):
    root=OUT/bench
    root.mkdir(exist_ok=True,parents=True)
    count=540 if bench=="hpatches" else 1500
    trials=1 if bench=="hpatches" else 5
    budget=1000 if bench=="hpatches" else 500
    freeze(root/"config.json",dict(source=digest(Path(__file__)),selection=selection,gpu=torch.cuda.get_device_name(),
          budget=budget,benchmark=bench,trials=trials,precision="bfloat16 refiner",warmup="one actual pair per pipeline",
          latency="separate fresh read, frontend, optional refiner and first downstream solve; interleaved pair order"))
    all_jobs=list(jobs(bench))
    assert len(all_jobs)==count
    for arm in ("parent","both"):
        _,files,ks,gt=all_jobs[0]
        values,shapes,ts,_=forward(parent,net,bench,files,19000,arm=="both",budget)
        solve(bench,values,shapes,ts,ks,gt,19000,arm,0)
    for i,(key,files,ks,gt) in enumerate(all_jobs):
        dst=root/f"{i:04d}.json"
        if dst.exists():
            assert json.loads(dst.read_text())["key"]==list(key)
            continue
        seed=26701+i
        arms=("parent","both") if i%2==0 else ("both","parent")
        rows=[]
        pipelines={}
        coords={}
        for arm in arms:
            torch.cuda.synchronize()
            tic=perf_counter()
            values,shapes,ts,stage=forward(parent,net,bench,files,seed,arm=="both",budget)
            started=perf_counter()
            v=solve(bench,values,shapes,ts,ks,gt,seed,arm,0)
            torch.cuda.synchronize()
            end=perf_counter()
            rows.append(dict(method=arm,trial=0,error=v))
            pipelines[arm]=dict(**stage,solve_ms=1000*(end-started),end_to_end_ms=1000*(end-tic))
            coords[arm]=values[:2]
            if arm=="both":
                learned=values
        for raw,again in zip(coords["parent"],coords["both"],strict=True):
            np.testing.assert_array_equal(raw,again)
        for method in METHODS:
            for trial in range(trials):
                if trial==0 and method in arms:
                    continue
                v=solve(bench,learned,shapes,ts,ks,gt,seed,method,trial)
                rows.append(dict(method=method,trial=trial,error=v))
        freeze(dst,dict(i=i,key=list(key),n=len(learned[0]),pipelines=pipelines,rows=rows))
        if (i+1)%100==0:
            print(bench,i+1,flush=True)
    all_rows=[json.loads(f.read_text()) for f in sorted(root.glob("????.json"))]
    assert len(all_rows)==count
    scores={}
    for method in METHODS:
        e=[v["error"] for obj in all_rows for v in obj["rows"] if v["method"]==method]
        assert len(e)==count*trials
        if bench=="hpatches":
            scores[method]=corner_auc([v if v is not None else np.inf for v in e],(3,5,10)).tolist()
        else:
            scores[method]=[100*auc([v if v is not None else 90. for v in e],k) for k in (5,10,20)]
    freeze(root/"scores.json",scores)


def main():
    wait_for(TRAIN/"complete")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    selection=json.loads((TRAIN/"selection.json").read_text())
    path=TRAIN/f"epoch-{selection['epoch']:02d}.pt"
    assert digest(path)==selection["checkpoint_sha256"]
    net=LocationScale().cuda().eval()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=False)["model"])
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    parent=GrayLoMa(AffineLoMaB()).eval()
    for bench in ("megadepth","scannet","hpatches"):
        compare(bench,net,parent,selection)


if __name__=="__main__":
    main()
