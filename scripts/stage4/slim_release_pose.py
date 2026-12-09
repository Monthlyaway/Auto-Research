"""Compare the authors' native image, feature-mask, calibration and RANSAC path to common-protocol scoring."""
import argparse
import json
from pathlib import Path
import runpy

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from slim_pose_baseline import CHECKPOINT,SLiM,indoor,outdoor,pairs
from slim_hpatches import SLIM
from openloris_office import digest,freeze
from rsvi_pose_report import auc

READ=runpy.run_path(str(SLIM/"src/datasets/utils/dataset.py"))
METRICS=runpy.run_path(str(SLIM/"utils/metrics.py"))
INDEX=Path("/data/edge/nfs/ycy/auto-research/slim-megadepth/data/scannet/index/scene_data/val_list")


@torch.inference_mode()
def run(benchmark):
    out=Path(f"outputs/stage4-slim-release-{benchmark}")
    out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cfg=outdoor() if benchmark=="megadepth" else indoor()
    model=SLiM(cfg.MODEL).cuda().eval()
    model.load_state_dict(torch.load(CHECKPOINT,map_location="cpu",weights_only=False)["state_dict"],strict=True)
    model.initial_forward()
    native=METRICS["estimate_pose"]
    freeze(out/"config.json",dict(benchmark=benchmark,source=digest(Path(__file__)),weight=digest(CHECKPOINT),
            matching="recommended default test.py, fp32, native read/resize/pad/scale; four refinement iterations",
            precision="CLI --amp is store_true, defaults to false; paper times reported with AMP",
            solver=digest(Path(native.__code__.co_filename)),threshold=cfg.TRAINER.RANSAC_PIXEL_THR,
            budgets=["all",500],scoring="all five random shuffles per pair, failures in denominator",
            torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),opencv=cv2.__version__))
    if benchmark=="scannet":
        intrinsics=dict(np.load(INDEX/"intrinsics.npz"))
        with np.load(INDEX/"test.npz") as a,np.load("data/scannet1500/test.npz") as b:
            np.testing.assert_array_equal(a["name"],b["name"])
            np.testing.assert_array_equal(a["rel_pose"],b["rel_pose"])
    for i,(key,files,ks,truth) in enumerate(pairs(benchmark)):
        dest=out/f"{i:04d}.json"
        pred=dest.with_suffix(".npz")
        if dest.exists():
            continue
        seed=9301+i
        if not pred.exists():
            torch.manual_seed(seed)
            data={}
            for j,path in enumerate(files):
                if benchmark=="megadepth":
                    view,mask,scale=READ["read_megadepth_gray"](str(path),cfg.IMAGE_SIZE,cfg.DATASET.MGDPT_DF,True)
                    data[f"mask{j}"]=F.interpolate(mask[None,None].float(),scale_factor=1/cfg.DATASET.MGDPT_COARSE_SCALE,
                              mode="nearest",recompute_scale_factor=False)[:,0].bool().cuda()
                else:
                    view=READ["read_scannet_gray"](str(path),resize=(640,480))
                    scale=torch.ones(2)
                data[f"image{j}"]=view[None].cuda()
                data[f"scale{j}"]=scale[None].cuda()
            model(data)
            xy=[data[f"fine_coord_{j}"].float().cpu().numpy() for j in (0,1)]
            assert xy[0].shape==xy[1].shape and np.isfinite(xy).all()
            with pred.with_suffix(".partial").open("wb") as f:
                np.savez_compressed(f,p=xy[0],q=xy[1])
            pred.with_suffix(".partial").replace(pred)
        with np.load(pred) as z:
            p,q=z["p"],z["q"]
        if benchmark=="scannet":
            K=intrinsics[files[0].parent.parent.name].reshape(3,3)
            ks=(K,K)
        rng=np.random.default_rng(seed)
        ids=np.arange(len(p))
        sub=rng.choice(ids,min(500,len(ids)),replace=False)
        trials=[]
        for budget,idx in [("all",ids),("500",sub)]:
            for t in range(5):
                order=np.random.RandomState(seed+t).permutation(idx)
                cv2.setRNGSeed(seed+t)
                est=native(p[order],q[order],*ks,cfg.TRAINER.RANSAC_PIXEL_THR,cfg.TRAINER.RANSAC_CONF)
                if est is None:
                    et,er=90.,90.
                else:
                    gt=np.column_stack(truth)
                    et,er=METRICS["relative_pose_error"](gt,*est[:2])
                trials.append(dict(budget=budget,trial=t,n=len(idx),et=float(et),er=float(er),valid=est is not None))
        freeze(dest,dict(key=key,index=i,trials=trials))
        if (i+1)%100==0:
            print(benchmark,i+1,flush=True)
    files=sorted(out.glob("????.json"))
    assert len(files)==1500
    rows=[r for f in files for r in json.loads(f.read_text())["trials"]]
    scores={}
    for budget in ("all","500"):
        rr=[r for r in rows if r["budget"]==budget]
        assert len(rr)==7500
        e=[max(r["et"],r["er"]) for r in rr]
        scores[budget]=dict(auc=[float(100*auc(e,k)) for k in (5,10,20)],
                            pairs=1500,trials=len(e),failures=sum(not r["valid"] for r in rr))
    freeze(out/"scores.json",scores)
    print(benchmark,scores,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("benchmarks",nargs="+",choices=("scannet","megadepth"))
    for b in parser.parse_args().benchmarks:
        run(b)
