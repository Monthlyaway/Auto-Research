"""Compare native RoMa v2 point precision against the same central refit used for the sparse Student."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from mega_pose import Mega1500, ROOT, compute_pose_error, compute_relative_pose, estimate_pose_cv2_ransac
from mega_uncertainty import central
from openloris_office import digest,freeze
from rsvi_romav2 import RoMaV2

PARENT = Path("outputs/stage3-mega")
OUT = Path("outputs/stage4-mega-dense-refit")


def pairs():
    data=Mega1500(str(ROOT))
    i=0
    for name,scene in zip(data.scene_names,data.scenes,strict=True):
        for j,info in enumerate(scene["pair_infos"]):
            a,b=info[0]
            poses=np.stack([scene["poses"][v] for v in (a,b)])
            gt=compute_relative_pose(poses[0,:3,:3],poses[0,:3,3],poses[1,:3,:3],poses[1,:3,3])
            yield i,[name,j,scene["image_paths"][a],scene["image_paths"][b]],np.stack([scene["intrinsics"][v] for v in (a,b)]),gt
            i+=1


@torch.inference_mode()
def observe(preset):
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    torch.set_float32_matmul_precision("highest")
    net=RoMaV2().eval()
    net.apply_setting(preset)
    folder=OUT/preset
    freeze(folder/"predict.json",dict(preset=preset,parent=digest(PARENT/preset/"config.json"),
           code=digest(Path(__file__)),weights=digest(Path("checkpoints/modern/hub/checkpoints/romav2.0.1.pt")),
           gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),sample="each native 5000, same 500 indices as archived raw",
           covariance="conditional target; bidirectional preset uses target block, including interpolated reverse samples"))
    for i,key,_,_ in pairs():
        dst=folder/f"{i:04d}.npz"
        if dst.exists():
            continue
        ref=json.loads((PARENT/preset/f"{i:04d}.json").read_text())
        assert ref["key"]==key
        files=[ROOT/f for f in key[2:]]
        sizes=[]
        for f in files:
            with Image.open(f) as im:
                sizes.append(im.size)
        size=np.array(sizes)
        scale=1200/size.max(1)
        (w,h),(wb,hb)=size*scale[:,None]
        seed=ref["seed"]
        torch.manual_seed(seed)
        field=net.match(*map(str,files))
        matches,precision=[],[]
        for trial in range(5):
            pts,_,aa,bb=net.sample(field,5000)
            p,q=net.to_pixel_coordinates(pts,h,w,hb,wb)
            idx=np.sort(np.random.default_rng(seed+557+trial).choice(len(p),500,replace=False))
            matches.append(torch.cat((p,q),1).cpu().numpy()[idx])
            target=bb if net.bidirectional else torch.stack((aa,bb),1)
            precision.append(target.float().cpu().numpy()[idx])
        with dst.with_suffix(".partial").open("wb") as f:
            np.savez_compressed(f,matches=matches,precision=precision,size=size,seed=seed)
        dst.with_suffix(".partial").replace(dst)
        if i%100==0:
            print(preset,"fields",i,flush=True)
    assert len(list(folder.glob("????.npz")))==1500
    (folder/"predict.complete").write_text("1500\n")


def solve(job):
    preset,i,key,ks,gt=job
    folder=OUT/preset
    ref=json.loads((PARENT/preset/f"{i:04d}.json").read_text())
    starts=[r for r in ref["rows"] if r["method"]=="raw"]
    assert ref["key"]==key and [r["trial"] for r in starts]==list(range(5))
    with np.load(folder/f"{i:04d}.npz") as z:
        size,seed=z["size"],int(z["seed"])
        matches,prec=z["matches"],z["precision"].astype(float)
    scale=1200/size.max(1)
    ks=ks.copy()
    ks[:,:2]*=scale[:,None,None]
    inv=[np.linalg.inv(k[:2,:2]) for k in ks]
    axes=size[1]/size[1].max()
    threshold=.5/sum(np.abs(k[:2,:2]).mean() for k in ks)
    rows=[]
    for trial,old in enumerate(starts):
        p,q=np.split(matches[trial],2,axis=1)
        order=np.random.RandomState(seed+4001+trial).permutation(len(p))
        cv2.setRNGSeed(seed+trial)
        try:
            init=estimate_pose_cv2_ransac(p[order],q[order],*ks,threshold,conf=.99999)
        except (AssertionError,cv2.error):
            init=None
        assert (init is not None)==old["valid"]
        if init is not None:
            start=(init[0],init[1][:,0])
            np.testing.assert_allclose(compute_pose_error(*start,*gt),[old["et"],old["er"]],atol=1e-6,rtol=0)
        x,y=[np.column_stack(((v-k[:2,2])@a.T,np.ones(len(v)))) for v,k,a in zip((p,q),ks,inv,strict=True)]
        vals,vecs=np.linalg.eigh(prec[trial])
        # Extremely uncertain bilinear samples can be nearly singular.
        cov=(vecs*(1/vals.clip(1e-6))[:,None,:])@vecs.transpose(0,2,1)
        cov*=axes[:,None]*axes[None,:]
        variants=dict(raw=np.broadcast_to(np.eye(2),cov.shape),weight=cov,
                      shuffled=cov[np.random.default_rng(seed+811).permutation(len(p))])
        for method,c in variants.items():
            m=central(start,x,y,inv,c) if init is not None else None
            valid=m is not None and all(np.isfinite(v).all() for v in m)
            et,er=compute_pose_error(*m,*gt) if valid else (90.,90.)
            rows.append(dict(trial=trial,method=method,valid=bool(valid),et=float(et),er=float(er)))
    freeze(folder/f"{i:04d}.json",dict(i=i,key=key,rows=rows))


def fit(preset):
    folder=OUT/preset
    assert int((folder/"predict.complete").read_text())==1500
    freeze(folder/"fit-config.json",dict(predict=digest(folder/"predict.json"),central=digest(Path(central.__code__.co_filename)),
           source=digest(Path(__file__)),opencv=cv2.__version__,budget=500,trials=5))
    jobs=[(preset,*job) for job in pairs() if not (folder/f"{job[0]:04d}.json").exists()]
    with ProcessPoolExecutor(8) as pool:
        for i,_ in enumerate(pool.map(solve,jobs,chunksize=3)):
            if i%100==0:
                print(preset,"fits",i,flush=True)
    assert len(list(folder.glob("????.json")))==1500
    (folder/"fit.complete").write_text("1500\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("preset",choices=("fast","mega1500"))
    parser.add_argument("stage",choices=("observe","fit"))
    a=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    (OUT/a.preset).mkdir(parents=True,exist_ok=True)
    (observe if a.stage=="observe" else fit)(a.preset)
