"""Apply the simulator's prior estimator to frozen real-image observations and starts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import cv2
import h5py
import numpy as np

from openloris_office import digest, freeze
from rsvi_density import weighted_fit
from rsvi_initialization import physical_rows
from rsvi_readout_scale import GRID, estimate_scale
from rsvi_roma import TumRS
from rsvi_solve import CENTER_NS, _load_mocap, release, truth_at
from rsvi_two_frame import RATE_SCALE, bearings, refine


def load(path):
    return json.loads(path.read_text())


def scale_predictions(x, y, tau, k, parents, replay):
    start, center, original = (p[0] for p in parents)
    results = dict(zip(("start","central","original_075"),parents,strict=True))
    stats = {}
    if start is None:
        assert center is None and original is None
        results.update({n:(None,0.) for n in ("central_start_075","central_start_010","estimated","start_if_zero")})
        return results,stats
    assert center is not None and original is not None
    if replay:
        for t, m in ((np.zeros_like(tau),center),(tau,original)):
            recomputed,_=refine(start,x,y,t,k)
            np.testing.assert_allclose(recomputed,m,rtol=0,atol=2e-6)
    tic=perf_counter()
    scale,stats=estimate_scale(center,x,y,tau,k.diagonal()[:2])
    select_ms=1000*(perf_counter()-tic)
    stats.update(scale=scale,selection_ms=select_ms)
    for name,s in (("central_start_075",RATE_SCALE),("central_start_010",.01),("estimated",scale)):
        tic=perf_counter()
        m=center if s==0 else weighted_fit(center,x,y,tau,k.diagonal()[:2],np.full(len(x),(s/RATE_SCALE)**2))[0]
        ms=1000*(perf_counter()-tic)+parents[1][1]+(select_ms if name=="estimated" else 0.)
        results[name]=(m,ms)
    results["start_if_zero"]=(start if scale==0 else results["estimated"][0],results["estimated"][1])
    return results,stats


def parent(rec, ms_key, initial=False):
    m=np.asarray(rec["model"])[:4] if rec["valid"] else None
    return m,0. if initial else rec[ms_key]


def pack(results, stats, gt, info):
    rows=[]
    for name,(m,ms) in results.items():
        rot,axis=(180.,180.) if m is None or gt is None else release.evaluate_R_t(gt[0],gt[1],m[:3],m[3])
        rows.append(dict(method=name,valid=m is not None,model=None if m is None else m.tolist(),
                         rotation=rot,translation_axis=axis,refine_ms=ms))
    return dict(info,selection=stats,rows=rows)


def write(path, payload):
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(payload,allow_nan=False)+"\n")
    tmp.replace(path)


def tum_pair(job):
    dst,tag,i,ids,ac,k,tau,truth=job
    ref=Path("outputs/rsvi-fit-romav2")/tag/f"{i:03d}.json"
    init=Path("outputs/rsvi-romav2-solver")/tag/"MSAC"/f"{i:03d}-ac_rs_7direct.json"
    base=load(init)
    archive={v["method"]:v for v in load(ref)}
    seq,cam,gap=tag.split("/")
    stamps=[int(s.split("_")[1]) for s in ids]
    assert [base["source_ns"],base["target_ns"]]==stamps and all(
        [r["source_ns"],r["target_ns"]]==stamps and r["truth_available"]==(truth is not None) for r in archive.values())
    original="physical" if cam=="cam1" else "false_rolling"
    parents=[parent(base,"solver_ms",True), parent(archive["pose_only"],"ms"),parent(archive[original],"ms")]
    models,stats=scale_predictions(bearings(ac[:,:2]),bearings(ac[:,2:4]),tau,k,parents,i==0)
    info=dict(sequence=int(seq[3:]),camera=cam,stride=int(gap[6:]),pair=i,ids=ids,truth_available=truth is not None,
              match_ms=base["match_ms"],gpu=base["gpu"],initial_ms=base["solver_ms"],baseline_m=None if truth is None else truth[2])
    payload=pack(models,stats,truth,info)
    for row,ref in zip(payload["rows"][1:3],(archive["pose_only"],archive[original]),strict=True):
        np.testing.assert_allclose([row[k] for k in ("rotation","translation_axis")],[ref[k] for k in ("rotation","translation_axis")],atol=1e-6)
    write(dst,payload)


def run_tum(a):
    root=Path("outputs/rsvi-romav2")
    for seq in range(3,11):
        mocap=_load_mocap(f"data/tum-rsvi/dataset-seq{seq}/mav0/mocap0/data.csv")
        for cam in ("cam1","cam0"):
            for gap in (10,20):
                tag=f"seq{seq}/{cam}/stride{gap}"
                cell=a.output/"tum"/tag
                cell.mkdir(parents=True,exist_ok=True)
                ds=TumRS(str(root/"views"/cam),sequences=[seq],strides=[gap],max_pairs=100)
                jobs=[]
                with h5py.File(root/tag/"acs.h5") as f:
                    cfg=json.loads(f.attrs["config"])
                    assert len(ds)==len(cfg["pairs"])==100 and f.attrs["complete"]
                    freeze(cell/"config.json",dict(extractor=cfg,parents=digest(Path("outputs/rsvi-fit-romav2")/tag/"config.json")))
                    for i,ids in enumerate(cfg["pairs"]):
                        dest=cell/f"{i:03d}.json"
                        if dest.exists():continue
                        entry=f["acs"][str(i)]
                        assert ids==[entry.attrs["id1"],entry.attrs["id2"]]==[ds.data[i]["id1"],ds.data[i]["id2"]]
                        ac=entry[:]
                        k=ds.K_undist
                        tau=physical_rows(bearings(ac[:,:2]),bearings(ac[:,2:4]),ds.K_dist,ds.dist)
                        stamps=[int(s.split("_")[1]) for s in ids]
                        truth=truth_at(stamps,mocap,ds.T_cam_imu,CENTER_NS if cam=="cam1" else 0.)
                        jobs.append((dest,tag,i,ids,ac,k,tau,truth))
                        if a.smoke:break
                with ProcessPoolExecutor(a.workers) as pool:
                    for _ in pool.map(tum_pair,jobs):pass
                if a.smoke:return
                assert len(list(cell.glob("???.json")))==100
                (cell/"complete").write_text("100\n")
                print(tag,flush=True)


def scannet_pair(job):
    i,key,truth,dst=job
    src=Path("outputs/scannet1500-matches/romav2")/f"{i:04d}.npz"
    with np.load(src) as z:
        np.testing.assert_array_equal(z["key"],key)
        p,q,k,size,scale,idx=[z[s] for s in ("p","q","k","size","scales","idx")]
    obj=load(Path("outputs/scannet1500-solvers/romav2")/f"{i:04d}.json")
    assert obj["key"]==key.tolist() and len(idx)==500 and obj["i"]==i
    native={(r["trial"],r["method"]):r for r in obj["rows"]}
    xy=[]; times=[]
    for v,(_,h),s in zip((p[idx],q[idx]),size,scale,strict=True):
        kk=k.copy()
        kk[:2]*=s
        xy.append(bearings((v-kk[:2,2])/kk.diagonal()[:2]))
        times.append((v[:,1]+.5)/(h*s)-.5)
    trials=[]
    for t in range(5):
        start=native[t,"all_native"]
        parents=[parent(start,"fit_ms",True),parent(native[t,"raw_central"],"fit_ms"),parent(native[t,"raw_rows"],"fit_ms")]
        models,stats=scale_predictions(*xy,np.column_stack(times),k,parents,i==0)
        trials.append(pack(models,stats,truth,dict(trial=t,initial_ms=start["fit_ms"],match_ms=start["match_ms"])))
    write(dst,dict(i=i,key=key.tolist(),trials=trials))


def run_scannet(a):
    cell=a.output/"scannet"
    cell.mkdir(parents=True,exist_ok=True)
    src=Path("outputs/scannet1500-solvers/romav2")
    assert int((src/"complete").read_text())==1500
    freeze(cell/"config.json",dict(parent=load(src/"config.json"),labels=digest(Path("data/scannet1500/test.npz"))))
    with np.load("data/scannet1500/test.npz") as z:
        keys,gt=z["name"],z["rel_pose"].reshape(-1,3,4)
    jobs=[(i,key,(pose[:,:3],pose[:,3]),cell/f"{i:04d}.json") for i,(key,pose) in enumerate(zip(keys,gt,strict=True))
          if not (cell/f"{i:04d}.json").exists()]
    with ProcessPoolExecutor(a.workers) as pool:
        for j,_ in enumerate(pool.map(scannet_pair,jobs[:1] if a.smoke else jobs),1):
            if j%100==0:print("ScanNet pairs",j,flush=True)
    if not a.smoke:
        assert len(list(cell.glob("????.json")))==1500
        (cell/"complete").write_text("1500\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=("tum","scannet"))
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-scale-real"))
    a=p.parse_args()
    cv2.setNumThreads(1)
    d=a.output/a.dataset
    d.mkdir(parents=True,exist_ok=True)
    freeze(d/"prior-config.json",dict(source=digest(Path(__file__)),grid=GRID.tolist(),
        scale_source=digest(Path(estimate_scale.__code__.co_filename)),fit_source=digest(Path(weighted_fit.__code__.co_filename)),
        opencv=cv2.__version__,workers=a.workers))
    (run_tum if a.dataset=="tum" else run_scannet)(a)
