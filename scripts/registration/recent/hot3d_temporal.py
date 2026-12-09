"""Test an externally specified 5 ms exposure using visual rates and reference-rate oracles."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import tarfile
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from hot3d_match import ArctanProjection, CENTER, FOCAL, maps
from hot3d_pose import transform
from openloris_office import digest, freeze
from penn_report import score_pose
from rsvi_covariance import fit
from rsvi_two_frame import bearings
from rsvi_visual import rotation_and_tracks

ROOT = Path("outputs/hot3d-temporal")
DURATION = .005
ORIENTATIONS = (("row",1,1),("reverse_row",1,-1),("column",0,1),("reverse_column",0,-1))


def relative(left,right):
    return np.linalg.solve(right,left)


def opt_rate(pose, delta_ns):
    return Rotation.from_matrix(pose[:3,:3]).as_rotvec()/(delta_ns*1e-9)


def rates(tar, cfg, stream, endpoints, dest):
    def field(i, name):
        return tar.extractfile(f"{i:06d}.{name}").read()
    @lru_cache(150)
    def data(i):
        view = json.loads(field(i,"cameras.json"))[stream]
        r,t = transform(view["T_world_from_camera"])
        pose = np.eye(4)
        pose[:3,:3],pose[:3,3] = r,t
        info = json.loads(field(i,"info.json"))
        assert info["sequence_id"] == cfg["clip"]["sequence"]
        return view["calibration"],info["image_timestamps_ns"][stream],pose
    @lru_cache(5)
    def image(i):
        c,_,_ = data(i)
        raw = cv2.imdecode(np.frombuffer(field(i,f"image_{stream}.jpg"),np.uint8),cv2.IMREAD_COLOR)
        assert raw.shape[:2] == (c["image_height"],c["image_width"])
        rect = cv2.remap(raw,maps(json.dumps(c,sort_keys=True)),None,cv2.INTER_LINEAR)
        return cv2.cvtColor(rect,cv2.COLOR_BGR2GRAY)
    k = np.array([[FOCAL,0,CENTER],[0,FOCAL,CENTER],[0,0,1.]])
    saved = {}
    for i in sorted(endpoints):
        path = dest/f"rate_{stream}_{i:03d}.json"
        c,stamp,pose = data(i)
        left,right = max(0,i-1),min(149,i+1)
        _,t0,p0=data(left)
        _,t1,p1=data(right)
        if not path.exists():
            tic=perf_counter()
            im0,im1=image(left),image(right)
            prepared=perf_counter()
            cv2.setRNGSeed(4700+i)
            omega,tr=rotation_and_tracks(t0,t1,im0,im1,k)
            ms=1000*(perf_counter()-prepared)
            freeze(path,dict(frame=i,stream=stream,stamp=stamp,triplet=[left,i,right],stamps=[t0,stamp,t1],
                  camera_serial=c["serial_number"],native_wh=[c["image_width"],c["image_height"]],
                  optical_rate=(omega if omega is not None else np.zeros(3)).tolist(),valid=omega is not None,
                  reference_rate=opt_rate(relative(p0,p1),t1-t0).tolist(),tracks=len(tr[1]) if tr is not None else 0,
                  load_remap_ms=1000*(prepared-tic),track_ms=ms,one_sided=i in (0,149)))
        v=json.loads(path.read_text())
        assert v["frame"]==i and v["stamps"]==[t0,stamp,t1] and v["stream"]==stream
        saved[i]=(v,pose)
    return saved


def solve(job):
    seq,stream,i,gap,records,poses = job
    stem = f"{stream}_{i:03d}_{gap:02d}"
    raw = Path("outputs/hot3d-matches")/seq/(stem+".npz")
    aux = Path("outputs/hot3d-precision")/seq/(stem+".npz")
    previous = json.loads((Path("outputs/hot3d-precision-solvers")/seq/(stem+".json")).read_text())
    base = json.loads((Path("outputs/hot3d-solvers")/seq/(stem+".json")).read_text())
    stamps = [r["stamp"] for r in records]
    with np.load(raw) as z,np.load(aux) as a:
        assert str(a["parent_sha"]) == digest(raw)
        np.testing.assert_array_equal(z["idx"],a["idx"])
        assert [i,i+gap] == z["frames"].tolist() == base["frames"] == previous["frames"]
        assert stamps == z["stamps"].tolist() == base["stamps"] == previous["stamps"]
        idx = z["idx"]
        x,y = [bearings((z[key][idx].astype(float)-CENTER)/FOCAL) for key in ("p","q")]
        tau = z["rows"][idx]
        grads = a["grad"]
        cov = np.linalg.inv(a["precision"].astype(float))
    far, = [r for r in base["rows"] if r["method"]=="far"]
    start = np.asarray(far["model"]) if far["valid"] else None
    gt = relative(*poses)
    means = {k:np.asarray([r[key] for r in records]) for k,key in
             (("neighbor","optical_rate"),("reference_neighbor","reference_rate"))}
    avg = opt_rate(gt,stamps[1]-stamps[0])
    # A constant angular-velocity axis has the same coordinates under its own rotation.
    means["reference_pair"] = np.stack([gt[:3,:3].T@avg,avg])
    modes = [("zero","row",1,1,0.)]
    modes.extend((name,axis,dim,sign,0.) for name in ("neighbor","reference_neighbor","reference_pair")
                 for axis,dim,sign in ORIENTATIONS)
    modes.append(("neighbor","row",1,1,.01))
    rows = []
    for name,axis,dim,sign,scale in modes:
        mode = f"{name}_{axis}"+("_010" if scale else "")
        mean = np.zeros((2,3)) if name=="zero" else means[name]*DURATION*sign
        tic = perf_counter()
        m = fit(start,x,y,tau[...,dim],grads[...,dim,:],np.full(2,FOCAL),cov,"angular",scale,mean)[0] if start is not None else None
        ms = 1000*(perf_counter()-tic)
        model = m.tolist() if m is not None else None
        b,r,t = score_pose(model,gt)
        assert abs(b-base["baseline_m"]) < 1e-10
        rows.append(dict(method=mode,model=model,valid=m is not None,fit_ms=ms,rotation=r,translation_axis=t))
    for name in ("7ac_affine_lm","central_cov","angular_cov","angular_010"):
        old, = [r for r in previous["rows"] if r["method"]==name]
        b,r,t = score_pose(old["model"],gt)
        if b>0:
            np.testing.assert_allclose([r,t],[old["rotation"],old["translation_axis"]],atol=.0002,rtol=0)
        rows.append({k:old[k] for k in ("method","model","valid","fit_ms","rotation","translation_axis")})
    freeze(ROOT/seq/(stem+".json"),dict(stream=stream,frames=[i,i+gap],stamps=stamps,baseline_m=b,
            reference_pair_rad_s=means["reference_pair"].tolist(),source_sha=digest(raw),aux_sha=digest(aux),rows=rows))


def run(seq,smoke):
    cell=ROOT/seq
    cell.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((Path("outputs/hot3d-matches")/seq/"config.json").read_text())
    assert cfg["clip"]["sequence"]==seq and cfg["focal"]==FOCAL and cfg["principal"]==CENTER
    assert digest(Path(ArctanProjection.project.__code__.co_filename))==cfg["toolkit"]
    path=Path("data/hot3d-clips")/Path(cfg["clip"]["path"]).name
    assert digest(path)==cfg["clip"]["sha256"]
    freeze(cell/"config.json",dict(parent=cfg,source=digest(Path(__file__)),timing_model_seconds=DURATION,
        projection=digest(Path(maps.__wrapped__.__code__.co_filename)),motion=digest(Path(rotation_and_tracks.__code__.co_filename)),
        fit=digest(Path(fit.__code__.co_filename)),opencv=cv2.__version__,axes=ORIENTATIONS))
    jobs=[]
    with tarfile.open(path,"r:") as tar:
        for stream in cfg["streams"]:
            pairs=[(i,g) for i in cfg["anchors"] for g in cfg["gaps"] if not (cell/f"{stream}_{i:03d}_{g:02d}.json").exists()]
            if smoke:pairs=pairs[:1]
            cache=rates(tar,cfg,stream,{j for i,g in pairs for j in (i,i+g)},cell)
            for i,g in pairs:
                records,poses=zip(cache[i],cache[i+g],strict=True)
                jobs.append((seq,stream,i,g,records,poses))
    if smoke:
        for job in jobs:solve(job)
        print(seq,"smoke",flush=True)
        return
    with ProcessPoolExecutor(5) as pool:
        for _ in pool.map(solve,jobs):
            pass
    assert len(list(cell.glob("*-?_???_??.json")))==96
    (cell/"complete").write_text("96\n")
    print(seq,96,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("sequence")
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    cv2.setNumThreads(1)
    run(a.sequence,a.smoke)
