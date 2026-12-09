"""Separate relocalization, support count and learned rejection on untrained ScanNet scenes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from openloris_office import digest,freeze
from rsvi_two_frame import bearings,refine


def solve(job):
    i,key,out=job
    out=out/f"{i:04d}.json"
    sparse=Path("outputs/scannet1500-matches/affineloma")/f"{i:04d}.npz"
    with np.load(sparse) as z, np.load(Path("outputs/scannet1500-teacher")/sparse.name) as d:
        np.testing.assert_array_equal(z["key"],key)
        np.testing.assert_array_equal(d["key"],key)
        np.testing.assert_array_equal(d["idx"],z["idx"])
        assert str(d["sparse_sha"])==digest(sparse) and np.all(z["scales"]==1.)
        idx=z["idx"]
        p,q=z["p"][idx],z["q"][idx]
        k,learned,target=z["k"],z["student"],d["target"]
        teacher_gate=(np.linalg.norm(target-q,axis=1)<=5)&(d["overlap"]>=.5)
        feature_ms={name:float(ms) for name,ms in (("teacher",d["ms"]),("student",z["student_ms"]),("raw",0.))}
    archive=json.loads((Path("outputs/scannet1500-solvers/affineloma")/out.name).read_text())
    assert archive["key"]==key.tolist() and archive["i"]==i
    parent={(r["method"],r["trial"]):r for r in archive["rows"]}
    methods={"raw":(q,np.arange(len(p))),"teacher_all":(target,np.arange(len(p))),
             "student_correction":(q+learned[:,:2],np.arange(len(p)))}
    support={}
    for family,gate,corrected in (("teacher",teacher_gate,target),("student",learned[:,2]>=.5,q+learned[:,:2])):
        n=int(gate.sum())
        rng=np.random.default_rng(1709+i)
        good=np.flatnonzero(gate)
        random=np.sort(rng.choice(len(p),n,replace=False))
        support[family]=dict(count=n,indices=idx[good].tolist(),random_indices=idx[random].tolist(),fallback=n<12)
        methods[family+"_gate"]=(q,good)
        methods[family+"_both"]=(corrected,good)
        methods[family+"_random_raw"]=(q,random)
        if family=="teacher":methods["teacher_random_dense"]=(target,random)
        if n<12:
            for name in methods:
                if name.startswith(family+"_") and name not in ("teacher_all","student_correction"):
                    methods[name]=methods["raw"]
    rows=[]
    for name,(dest,ids) in methods.items():
        x,y=[bearings((v[ids]-k[:2,2])/k.diagonal()[:2]) for v in (p,dest)]
        for trial in range(5):
            start=parent["raw_native",trial]
            tic=perf_counter()
            m=refine(np.asarray(start["model"]),x,y,np.zeros((len(x),2)),k)[0] if start["valid"] and len(x)>=7 else None
            ms=1000*(perf_counter()-tic)
            if name in ("raw","student_both"):
                ref=parent["raw_central" if name=="raw" else "student_central",trial]
                assert (m is not None)==ref["valid"]
                if m is not None:np.testing.assert_allclose(m,ref["model"],atol=1e-7,rtol=0)
            rows.append(dict(method=name,trial=trial,n=len(x),model=None if m is None else m.tolist(),
                feature_ms=feature_ms[name.split("_")[0]],fit_ms=ms,initial_ms=start["fit_ms"],match_ms=start["match_ms"]))
    tmp=out.with_suffix(".partial")
    tmp.write_text(json.dumps(dict(i=i,key=key.tolist(),support=support,rows=rows),allow_nan=False)+"\n")
    tmp.replace(out)


def run(a):
    src=Path("outputs/scannet1500-teacher")
    dest=Path("outputs/scannet1500-teacher-solvers")
    dest.mkdir(exist_ok=True)
    freeze(dest/"config.json",dict(source=digest(Path(__file__)),teacher=json.loads((src/"config.json").read_text()),
          parent=digest(Path("outputs/scannet1500-solvers/affineloma/config.json")),fit=digest(Path(refine.__code__.co_filename)),
          trials=5,worker_count=a.workers,random_seed_offset=1709))
    with np.load("data/scannet1500/test.npz") as z:keys=z["name"]
    jobs=[(i,keys[i],dest) for i in range(a.begin,a.end) if not (dest/f"{i:04d}.json").exists()]
    with ProcessPoolExecutor(a.workers) as pool:
        for _ in pool.map(solve,jobs):pass
    print(a.begin,a.end,flush=True)
    if a.end==1500:
        assert len(list(dest.glob("????.json")))==int((src/"complete").read_text())==1500
        (dest/"complete").write_text("1500\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--begin",type=int,required=True)
    p.add_argument("--end",type=int,required=True)
    cv2.setNumThreads(1)
    run(p.parse_args())
