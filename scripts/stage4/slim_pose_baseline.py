"""Evaluate SLiM's released checkpoint on the official MegaDepth and ScanNet pose pairs."""
import argparse
import json
from pathlib import Path
import sys
from runpy import run_path
from time import perf_counter

import cv2
import numpy as np
import torch

from slim_hpatches import CHECKPOINT, SLiM, elapsed, match_slim
from configs.cfg_indoor_test import get_cfg_defaults as indoor
from configs.cfg_outdoor_test import get_cfg_defaults as outdoor
from openloris_office import digest, freeze
from rsvi_pose_report import auc

sys.path.insert(0,str(Path("artifacts/recent/romav2/source/src").resolve()))
Mega1500=run_path("artifacts/recent/romav2/source/src/romav2/benchmarks/mega1500.py")["Mega1500"]
from romav2.geometry import compute_pose_error,compute_relative_pose,estimate_pose_cv2_ransac


def pairs(benchmark):
    if benchmark=="megadepth":
        root=Path("data/megadepth")
        dataset=Mega1500(str(root))
        for name,scene in zip(dataset.scene_names,dataset.scenes,strict=True):
            for i,info in enumerate(scene["pair_infos"]):
                ids=info[0]
                files=[root/scene["image_paths"][j] for j in ids]
                cams=[scene["poses"][j] for j in ids]
                truth=compute_relative_pose(cams[0][:3,:3],cams[0][:3,3],cams[1][:3,:3],cams[1][:3,3])
                yield [name,i,*[str(p.relative_to(root)) for p in files]],files,[scene["intrinsics"][j] for j in ids],truth
    else:
        root=Path("data/scannet1500")
        with np.load(root/"test.npz") as z:
            for key,pose in zip(z["name"],z["rel_pose"],strict=True):
                scene,sub,f0,f1=map(int,key)
                base=root/"scans_test"/f"scene{scene:04d}_{sub:02d}"
                K=np.loadtxt(base/"intrinsic/intrinsic_color.txt")[:3,:3]
                T=pose.reshape(3,4)
                yield key.tolist(),[base/"color"/f"{j}.jpg" for j in (f0,f1)],[K,K],(T[:3,:3],T[:3,3])


@torch.inference_mode()
def run(benchmark):
    out=Path(f"outputs/stage4-slim-{benchmark}")
    out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cfg=outdoor() if benchmark=="megadepth" else indoor()
    model=SLiM(cfg.MODEL).cuda().eval()
    model.load_state_dict(torch.load(CHECKPOINT,map_location="cpu",weights_only=False)["state_dict"],strict=True)
    report=dict(benchmark=benchmark,model="released SLiM, outdoor training checkpoint",checkpoint=digest(CHECKPOINT),
        inputs="outdoor long edge 1184, indoor 640x480, valid canvas mask; indexed coordinates mapped to RoMa evaluation chart",
        solver="released RoMa v2 five-point 0.5 px confidence .99999; five shuffles, failures 90deg",
        budgets=["all released valid matches",500],torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
        source=digest(Path(__file__)),matcher=digest(Path(match_slim.__wrapped__.__code__.co_filename)),opencv=cv2.__version__,
        release_solver=digest(Path(estimate_pose_cv2_ransac.__code__.co_filename)))
    freeze(out/"config.json",report)
    for i,(key,files,ks,truth) in enumerate(pairs(benchmark)):
        dst=out/f"{i:04d}.json"
        if dst.exists():
            assert json.loads(dst.read_text())["key"]==key
            continue
        images=[]
        ratios=[]
        for path in files:
            im=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
            h,w=im.shape
            if benchmark=="megadepth":
                s=cfg.IMAGE_SIZE/max(h,w)
                wh=(round(w*s),round(h*s))
                scoring=1200/max(h,w)
            else:
                wh=(640,480)
                scoring=480/min(w,h)
            ratios.append((scoring, scoring*np.array((w,h))/wh))
            images.append(cv2.resize(im,wh))
        matrices=[m.copy() for m in ks]
        for m,(s,_) in zip(matrices,ratios,strict=True):
            m[:2]*=s
        seed=(26701 if benchmark=="megadepth" else 19547)+i
        torch.manual_seed(seed)
        torch.cuda.synchronize()
        tic=perf_counter()
        coords=match_slim(model,images,cfg.DATASET.MGDPT_COARSE_SCALE)
        match_ms=elapsed(tic)
        valid=np.ones(len(coords[0]),dtype=bool)
        for pts,im in zip(coords,images,strict=True):
            valid &= np.isfinite(pts).all(1)&((pts>=0)&(pts<im.shape[::-1])).all(1)
        p,q=[pts[valid]*ratio for pts,(_,ratio) in zip(coords,ratios,strict=True)]
        cap=np.sort(np.random.default_rng(seed+557).choice(len(p),min(500,len(p)),replace=False))
        th=.5/sum(np.abs(k[:2,:2]).mean() for k in matrices)
        trials=[]
        for budget,ids in [("all",np.arange(len(p))),("500",cap)]:
            for trial in range(5):
                order=np.random.RandomState(seed+4001+trial).permutation(ids)
                cv2.setRNGSeed(seed+trial)
                try:
                    pose=estimate_pose_cv2_ransac(p[order],q[order],*matrices,th,conf=.99999)
                except (cv2.error,AssertionError):
                    pose=None
                et,er=compute_pose_error(*truth,pose[0],pose[1][:,0]) if pose is not None else (90.,90.)
                trials.append(dict(budget=budget,trial=trial,n=len(ids),valid=pose is not None,
                                   et=float(et),er=float(er)))
        freeze(dst,dict(key=key,index=i,match_ms=match_ms,trials=trials))
        if (i+1)%100==0:
            print(benchmark,i+1,flush=True)
    files=sorted(out.glob("????.json"))
    assert len(files)==1500
    rows=[t for f in files for t in json.loads(f.read_text())["trials"]]
    scores={}
    for budget in ("all","500"):
        rr=[r for r in rows if r["budget"]==budget]
        assert len(rr)==7500
        errors=[max(r["er"],r["et"]) for r in rr]
        scores[budget]=dict(auc=[100*float(auc(errors,k)) for k in (5,10,20)],
                            pairs=1500,trials=len(rr),failures=sum(not r["valid"] for r in rr))
    freeze(out/"scores.json",scores)
    print(benchmark,scores,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("benchmark",choices=("megadepth","scannet"))
    run(parser.parse_args().benchmark)
