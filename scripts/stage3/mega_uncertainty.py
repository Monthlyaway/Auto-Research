"""Zero-shot MegaDepth covariance transfer, with per-camera intrinsics and frozen starts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import torch

from covariance_transfer import frozen_models,predict
from mega_pose import Mega1500, ROOT, compute_relative_pose, compute_pose_error, estimate_pose_cv2_ransac
from openloris_office import digest,freeze

PARENT=Path("outputs/stage3-mega/affineloma")
OUT=Path("outputs/stage3-mega-uncertainty")
CASES=("raw","corrected","weight","both","shuffled")


def predict_all(smoke):
    assert int((PARENT/"complete").read_text())==1500
    nets,hashes=frozen_models()
    OUT.mkdir(parents=True,exist_ok=True)
    freeze(OUT/"predict.json",dict(checkpoints=hashes,parent=digest(PARENT/"config.json"),source=digest(Path(__file__)),
           inference=digest(Path(predict.__code__.co_filename)),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__)))
    for i in range(1 if smoke else 1500):
        file=OUT/f"{i:04d}.npz"
        if file.exists():continue
        parent=PARENT/file.name
        entry=json.loads(parent.with_suffix(".json").read_text())
        with np.load(parent) as z:
            p,q=z["p"][z["idx"]],z["q"][z["idx"]]
            jac=z["jac"]
        images=[cv2.imread(str(ROOT/path),cv2.IMREAD_GRAYSCALE) for path in entry["key"][2:]]
        assert all(im is not None for im in images)
        torch.cuda.synchronize()
        tic=perf_counter()
        delta,cov=predict(nets,images,p,q,jac)
        ms=1000*(perf_counter()-tic)
        tmp=file.with_suffix(".partial")
        with tmp.open("wb") as f:np.savez_compressed(f,key=entry["key"],size=[im.shape[::-1] for im in images],
                delta=delta,cov=cov,ms=ms,parent_sha=digest(parent))
        tmp.replace(file)
        if i%100==0:print("predict",i,flush=True)
    if not smoke:
        assert len(list(OUT.glob("????.npz")))==1500
        (OUT/"predict.complete").write_text("1500\n")


def central(start,x,y,kinv,cov):
    r0,t0=start
    t0=t0/np.linalg.norm(t0)
    u=np.eye(3)[np.argmin(abs(t0))]
    u-=np.dot(u,t0)*t0
    u/=np.linalg.norm(u)
    basis=np.column_stack((u,np.cross(t0,u)))

    def unpack(v):
        t=t0+basis@v[3:]
        return Rotation.from_rotvec(v[:3]).as_matrix()@r0,t/np.linalg.norm(t)

    def incidence(r,t):
        line_y=np.cross(t,x@r.T)
        line_x=np.cross(y,t)@r
        # A pixel increment changes a calibrated bearing by K^{-1}[:2,:2].
        gx,gy=line_x[:,:2]@kinv[0],line_y[:,:2]@kinv[1]
        var=np.maximum(np.einsum("ni,nij,nj->n",gy,cov,gy),1e-24)
        return np.einsum("ni,ni->n",y,line_y),var,(gx*gx+gy*gy).sum(1)

    _,v0,den=incidence(r0,t0)
    ratio=np.median(v0/den.clip(1e-24))
    def residual(param):
        signed,var,_=incidence(*unpack(param))
        return signed*np.sqrt(ratio/var)
    param=np.zeros(5)
    for scale in (3.,1.):
        result=least_squares(residual,param,loss="cauchy",f_scale=scale,max_nfev=30,ftol=1e-6,gtol=1e-6,xtol=1e-6)
        param=result.x
    return unpack(param)


def solve(job):
    i,key,ks,truth=job
    path=OUT/f"{i:04d}.npz"
    ref=json.loads((PARENT/f"{i:04d}.json").read_text())
    assert ref["key"]==key
    baseline=[r for r in ref["rows"] if r["method"]=="raw"]
    with np.load(PARENT/path.name) as z,np.load(path) as pred:
        assert pred["key"].tolist()==list(map(str,key)) and str(pred["parent_sha"])==digest(PARENT/path.name)
        p,q=[z[name][z["idx"]] for name in ("p","q")]
        delta,cov=pred["delta"],pred["cov"].astype(float)
        scale=1200/pred["size"].max(1)
    kk=[k.copy() for k in ks]
    for k,s in zip(kk,scale,strict=True):k[:2]*=s
    kinv=[np.linalg.inv(k[:2,:2]) for k in kk]
    p,q=p*scale[0],q*scale[1]
    cov*=scale[1]**2
    new=q+delta*scale[1]
    def rays(v,idx):
        return np.column_stack(((v-kk[idx][:2,2])@kinv[idx].T,np.ones(len(v))))
    x,y,y_new=rays(p,0),rays(q,1),rays(new,1)
    eye=np.broadcast_to(np.eye(2),cov.shape)
    seed=ref["seed"]
    shuffled=cov[np.random.default_rng(seed+811).permutation(len(q))]
    variants=dict(raw=(y,eye),corrected=(y_new,eye),weight=(y,cov),both=(y_new,cov),shuffled=(y_new,shuffled))
    threshold=.5/sum(np.abs(k[:2,:2]).mean() for k in kk)
    rows=[]
    for trial,old in enumerate(baseline):
        order=np.random.RandomState(seed+4001+trial).permutation(len(x))
        cv2.setRNGSeed(seed+trial)
        start=None
        try:
            initial=estimate_pose_cv2_ransac(p[order],q[order],*kk,threshold,conf=.99999)
            if initial is not None:start=(initial[0],initial[1][:,0])
        except (AssertionError,cv2.error):
            pass
        assert old["trial"]==trial and old["valid"]==(start is not None)
        if start is not None:np.testing.assert_allclose(compute_pose_error(*start,*truth),[old["et"],old["er"]],atol=1e-6,rtol=0)
        for name,(dst,weight) in variants.items():
            tic=perf_counter()
            final=central(start,x,dst,kinv,weight) if start is not None and len(x)>=7 else None
            ms=1000*(perf_counter()-tic)
            valid=final is not None and all(np.isfinite(v).all() for v in final)
            et,er=compute_pose_error(*final,*truth) if valid else (90.,90.)
            rows.append(dict(method=name,trial=trial,valid=bool(valid),et=float(et),er=float(er),fit_ms=ms))
    freeze(path.with_suffix(".json"),dict(i=i,key=key,n=len(x),rows=rows))


def evaluate(smoke,workers):
    bench=Mega1500(str(ROOT))
    if not smoke:assert int((OUT/"predict.complete").read_text())==1500
    freeze(OUT/"fit-config.json",dict(solver=digest(Path(__file__)),parent=digest(PARENT/"config.json"),
           infer=digest(OUT/"predict.json"),opencv=cv2.__version__,cases=CASES,scale="1200 per view",trials=5,
           loss="target conditional Sampson, median-to-symmetric normalization, Cauchy scales 3,1, same raw 5pt"))
    jobs=[]
    i=0
    for name,scene in zip(bench.scene_names,bench.scenes,strict=True):
        for j,info in enumerate(scene["pair_infos"]):
            ab=info[0]
            if not (OUT/f"{i:04d}.json").exists() and (not smoke or i==0):
                t1,t2=[scene["poses"][v] for v in ab]
                truth=compute_relative_pose(t1[:3,:3],t1[:3,3],t2[:3,:3],t2[:3,3])
                jobs.append((i,[name,j,*[scene["image_paths"][v] for v in ab]],[scene["intrinsics"][v] for v in ab],truth))
            i+=1
    with ProcessPoolExecutor(workers) as pool:
        for n,_ in enumerate(pool.map(solve,jobs,chunksize=2)):
            if n%100==0:print("pose",n,flush=True)
    if not smoke:
        assert len(list(OUT.glob("????.json")))==i==1500
        (OUT/"fit.complete").write_text("1500\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["predict","fit"])
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if a.stage=="predict":predict_all(a.smoke)
    else:evaluate(a.smoke,a.workers)
