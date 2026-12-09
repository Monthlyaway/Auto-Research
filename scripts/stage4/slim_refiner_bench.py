"""Evaluate the independently selected real-data checkpoint against its identical frozen parent."""
import json
from itertools import permutations
from pathlib import Path
import socket
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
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
METHODS=("initial","parent","coords","weight","both","shuffled")
TIMED=("initial","parent","both")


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
    # LoMa returns edge-origin pixel coordinates. The RoMa v2 ScanNet and
    # LoMa HPatches evaluators subtract 0.5 in the scoring image. The RoMa
    # v2 MegaDepth evaluator passes the scaled coordinates directly.
    offset=0. if bench=="megadepth" else .5
    return (p@a.T-offset,q@b.T-offset,delta@b.T,b@cov@b.T),shapes,[m[1] for m in transforms],dict(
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
        h=start
        if method!="initial" and start is not None:
            h=refit(p,revised,np.zeros_like(weight),weight,start,shapes[0],"full" if valid else "uniform")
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
    if init is None:
        return None
    if method=="initial":
        error=float(max(compute_pose_error(*gt,init[0],init[1][:,0])))
        return error if np.isfinite(error) else None
    if len(q)<7:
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
    cpu=next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
             if line.startswith("model name"))
    freeze(root/"config.json",dict(source=digest(Path(__file__)),selection=selection,gpu=torch.cuda.get_device_name(),
          hostname=socket.gethostname(),cpu=cpu,torch=str(torch.__version__),opencv=cv2.__version__,
          pixel_origin="raw scaled LoMa points for MegaDepth; subtract 0.5 from scaled points on ScanNet and HPatches",
          budget=budget,benchmark=bench,trials=trials,precision="bfloat16 refiner",warmup="one actual pair per pipeline",
          latency="separate fresh read, frontend, optional refiner and first downstream solve; interleaved pair order"))
    all_jobs=list(jobs(bench))
    assert len(all_jobs)==count
    for arm in TIMED:
        _,files,ks,gt=all_jobs[0]
        values,shapes,ts,_=forward(parent,net,bench,files,19000,arm=="both",budget)
        solve(bench,values,shapes,ts,ks,gt,19000,arm,0)
    orders=list(permutations(TIMED))
    for i,(key,files,ks,gt) in enumerate(all_jobs):
        dst=root/f"{i:04d}.json"
        if dst.exists():
            assert json.loads(dst.read_text())["key"]==list(key)
            continue
        seed=26701+i
        arms=orders[i%len(orders)]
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
        for arm in ("parent","both"):
            for raw,again in zip(coords["initial"],coords[arm],strict=True):
                np.testing.assert_array_equal(raw,again)
        for method in METHODS:
            for trial in range(trials):
                if trial==0 and method in arms:
                    continue
                v=solve(bench,learned,shapes,ts,ks,gt,seed,method,trial)
                rows.append(dict(method=method,trial=trial,error=v))
        freeze(dst,dict(i=i,key=list(key),n=len(learned[0]),order=arms,pipelines=pipelines,rows=rows))
        if (i+1)%100==0:
            print(bench,i+1,flush=True)
    all_rows=[json.loads(f.read_text()) for f in sorted(root.glob("????.json"))]
    assert len(all_rows)==count
    summarize(bench,root,all_rows,trials)


def summarize(bench,root,records,trials):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hpatches=bench=="hpatches"
    groups={"all":records}
    if hpatches:
        for split,count in (("dev",120),("test",420)):
            subset=[r for r in records if r["key"][0]==split]
            assert len(subset)==count
            groups[split]=subset
    expected={(method,t) for method in METHODS for t in range(trials)}
    for i,row in enumerate(records):
        assert row["i"]==i and set(row["pipelines"])==set(TIMED)
        assert len(row["rows"])==len(expected) and {(v["method"],v["trial"]) for v in row["rows"]}==expected
    thresholds=(3,5,10) if hpatches else (5,10,20)
    accuracy,timing=[],[]
    for split,subset in groups.items():
        for method in METHODS:
            errors=[v["error"] for r in subset for v in r["rows"] if v["method"]==method]
            values=[np.inf if v is None else v for v in errors]
            if hpatches:
                metrics=corner_auc(values,thresholds)
            else:
                values=np.where(np.isfinite(values),values,90.)
                metrics=[100*auc(values,t) for t in thresholds]
            accuracy.append(dict(split=split,method=method,pairs=len(subset),trials=len(errors),
                failed_trials=sum(e is None for e in errors),**{f"auc{t}":float(v) for t,v in zip(thresholds,metrics,strict=True)}))
        for method in TIMED:
            times=pd.DataFrame([r["pipelines"][method] for r in subset])
            assert np.isfinite(times).all().all() and (times>=0).all().all()
            timing.append(dict(split=split,method=method,pairs=len(subset),
                  **{f"{key}_{name}":float(times[key].quantile(q)) for key in times
                     for name,q in (("median",.5),("p90",.9))}))
    acc=pd.DataFrame(accuracy)
    latency=pd.DataFrame(timing)
    acc.to_csv(root/"accuracy.csv",index=False)
    latency.to_csv(root/"latency.csv",index=False)
    freeze(root/"scores.json",{r["method"]:[r[f"auc{t}"] for t in thresholds] for r in accuracy if r["split"]=="all"})
    primary="test" if hpatches else "all"
    timed=acc[acc.split==primary].merge(latency[latency.split==primary],on=["split","method","pairs"])
    fig,ax=plt.subplots(figsize=(6.4,4.2),layout="constrained")
    metric=f"auc{thresholds[0]}"
    for row in timed.itertuples():
        x,y=row.end_to_end_ms_median,getattr(row,metric)
        ax.scatter(x,y,label=row.method)
    frontier=timed.sort_values(["end_to_end_ms_median",metric],ascending=[True,False]).drop_duplicates("end_to_end_ms_median")
    frontier=frontier[frontier[metric]>frontier[metric].cummax().shift(fill_value=-np.inf)]
    ax.plot(frontier.end_to_end_ms_median,frontier[metric],color="0.45",linewidth=1,zorder=0)
    gpu=json.loads((root/"config.json").read_text())["gpu"]
    ax.set(xlabel=f"Median end-to-end latency (ms, {gpu})",
           ylabel="Corner AUC at 3 px (%)" if hpatches else "Pose AUC at 5° (%)",
           title=f"{bench}, {len(groups[primary])} pairs")
    ax.legend()
    fig.savefig(root/"pareto.png",dpi=160)
    plt.close(fig)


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
