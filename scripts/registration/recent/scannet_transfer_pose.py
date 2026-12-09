"""Run the native five-trial ScanNet evaluators and frozen point/row refits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from openloris_office import digest,freeze
from rsvi_romav2 import RoMaV2
from rsvi_loma import LoMa
from romav2.geometry import estimate_pose_cv2_ransac as dense_pose
from loma.geometry import estimate_pose_cv2_ransac as sparse_pose
from rsvi_two_frame import bearings,refine


def solve(job):
    i,key,family,src,dst=job
    with np.load(src) as z:
        np.testing.assert_array_equal(z["key"],key)
        p,q,k,size,scale,idx,seed=[z[s] for s in ("p","q","k","size","scales","idx","seed")]
        seed=int(seed)
        assert len(idx)==min(500,len(p))
        variants={"all":(p,q),"raw":(p[idx],q[idx])}
        costs={"all":0.,"raw":0.}
        if family=="affineloma":
            for name in ("student","patch2pix"):
                if name=="student":
                    v=z[name]
                    p1,p2=p[idx],q[idx]+v[:,:2]
                    good=v[:,2]>=.5
                else:
                    fine=z[name]
                    p1,p2=fine[:,:2],fine[:,2:]
                    good=z["probability"]>.5
                variants[name]=(p1[good],p2[good]) if good.sum()>=12 else variants["raw"]
                costs[name]=float(z[name+"_ms"])
        match_ms=float(z["match_ms"])
    mats=[]
    for s in scale:
        kk=k.copy()
        kk[:2]*=s
        mats.append(kk)
    threshold=.5/sum(np.abs(m[:2,:2]).mean() for m in mats)
    fn=dense_pose if family=="romav2" else sparse_pose
    rows=[]
    def store(name,trial,m,n,elapsed,base_ms,extra_ms):
        ok=m is not None and np.isfinite(m).all()
        rows.append(dict(method=name,trial=trial,valid=bool(ok),model=m.tolist() if ok else None,n=n,
                    fit_ms=elapsed,initial_ms=base_ms,feature_ms=extra_ms,match_ms=match_ms))
    native={}
    for name,(left,right) in variants.items():
        rng=np.random.RandomState(seed+331)
        order=np.arange(len(left))
        for trial in range(5):
            tic=perf_counter()
            order=order[rng.permutation(len(order))]
            cv2.setRNGSeed(seed+trial)
            model=None
            try:
                estimate=fn(left[order],right[order],*mats,threshold,conf=.99999)
                if estimate is not None:
                    r,t,_=estimate
                    model=np.vstack((r,t.ravel()))
            except (cv2.error,AssertionError):
                pass
            ms=(perf_counter()-tic)*1000
            store(name+"_native",trial,model,len(order),ms,0.,costs[name])
            native[name,trial]=(model,ms)
    for name,(left,right) in variants.items():
        if name=="all":continue
        x,y=[bearings((v-m[:2,2])/m.diagonal()[:2]) for v,m in zip((left,right),mats,strict=True)]
        # Preserve release rays at both short-side-480 and original resolutions.
        # The +.5 in the dense chart inverts the prescribed pixel offset.
        off=.5 if family=="romav2" else 0.
        tau=np.column_stack([(v[:,1]+off)/(h*s)-.5
                             for v,(_,h),s in zip((left,right),size,scale,strict=True)])
        permutation=np.random.default_rng(seed+181).permutation(len(x))
        cases={"central":np.zeros_like(tau),"rows":tau}
        if name=="raw":cases["shuffled"]=tau[permutation]
        for trial in range(5):
            init,base_ms=native["all" if family=="romav2" else "raw",trial]
            for variant,tt in cases.items():
                tic=perf_counter()
                m=refine(init,x,y,tt,k)[0] if init is not None and len(x)>=7 else None
                ms=(perf_counter()-tic)*1000
                store(name+"_"+variant,trial,m,len(x),ms,base_ms,costs[name])
    tmp=dst.with_suffix(".partial")
    tmp.write_text(json.dumps(dict(i=i,key=key.tolist(),family=family,rows=rows),allow_nan=False)+"\n")
    tmp.replace(dst)


def run(a):
    src=Path("outputs/scannet1500-matches")/a.family
    out=Path("outputs/scannet1500-solvers")/a.family
    out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((src/"config.json").read_text())
    assert cfg["archive"]==json.loads(Path("data/scannet1500/manifest.json").read_text())
    freeze(out/"config.json",dict(matcher=cfg,opencv=cv2.__version__,source=digest(Path(__file__)),
                      solver=digest(Path((dense_pose if a.family=="romav2" else sparse_pose).__code__.co_filename)),
                      refine=digest(Path(refine.__code__.co_filename)),shuffles=5,worker_count=a.workers))
    with np.load("data/scannet1500/test.npz") as z:names=z["name"]
    if not a.smoke:assert int((src/"complete").read_text())==len(names)==1500
    jobs=[]
    for i,key in enumerate(names[:1] if a.smoke else names):
        dst=out/f"{i:04d}.json"
        if not dst.exists():jobs.append((i,key,a.family,src/f"{i:04d}.npz",dst))
    with ProcessPoolExecutor(a.workers) as pool:
        for n,_ in enumerate(pool.map(solve,jobs),1):
            if n%100==0 or a.smoke:print(a.family,n,flush=True)
    if not a.smoke:
        assert len(list(out.glob("????.json")))==1500
        (out/"complete").write_text("1500\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("family",choices=["romav2","affineloma"])
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
