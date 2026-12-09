"""Recover two-view poses before scoring against the independent stored camera trajectory."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tarfile
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from openloris_office import digest, freeze
from rsvi_gap_cheirality import decompose
from rsvi_gap_pose import estimate_pose_cv2_ransac
from rsvi_solve import release
from rsvi_two_frame import bearings, refine


def predict(file, cfg):
    with np.load(file) as d:
        frames = d["frames"].tolist()
        stamps = d["stamps"].tolist()
        stream = str(d["stream"])
        assert int(d["clip"]) == cfg["clip"]["clip"]
        p,q,axes,idx,seed = [d[k] for k in ("p","q","rows","idx","seed")]
        match_ms = float(d["ms"])
    assert len(p) == len(q) == len(axes) == 5000 and len(np.unique(idx)) == len(idx) == 500
    f,c = cfg["focal"], cfg["principal"]
    k = np.array([[f,0,c],[0,f,c],[0,0,1.]])
    order = np.random.RandomState(int(seed)+331).permutation(len(p))
    starts = {}
    for method in ("native","far","magsac"):
        tic = perf_counter()
        cv2.setRNGSeed(int(seed))
        if method == "native":
            try:
                r,t,_ = estimate_pose_cv2_ransac(p[order],q[order],k,k,1/f,conf=.99999)
                m = np.vstack((r,t.reshape(1,3)))
            except (cv2.error, AssertionError):
                m = None
        else:
            pp,qq = [(np.linalg.inv(k[:2,:2]) @ (v[order]-k[None,:2,2]).T).T for v in (p,q)]
            e,mask = cv2.findEssentialMat(pp,qq,np.eye(3),method=cv2.RANSAC if method=="far" else cv2.USAC_MAGSAC,
                                        threshold=1/f,prob=.99999)
            m,_,_ = decompose(e,pp,qq,mask,1e9)
        starts[method] = m,1000*(perf_counter()-tic)
    rows = []
    def save(method, m, ms, initial):
        ok = m is not None and np.isfinite(m).all() and np.linalg.norm(m[3])>0
        rows.append(dict(method=method, valid=bool(ok), model=m.tolist() if ok else None, fit_ms=ms, initial_ms=initial))
    for mode,(m,ms) in starts.items():
        save(mode,m,ms,0.)
    x,y = [bearings((v[idx]-c)/f) for v in (p,q)]
    times = axes[idx,:,1]
    fake = times[np.random.default_rng(int(seed)+181).permutation(len(idx))]
    for method,tt in (("central",np.zeros_like(times)),("sensor_rows",times),("sensor_columns",axes[idx,:,0]),("shuffle_rows",fake)):
        m,init_ms = starts["far"]
        tic = perf_counter()
        if m is not None:
            m,_ = refine(m,x,y,tt,k)
        save(method,m,1000*(perf_counter()-tic),init_ms)
    return dict(match_ms=match_ms,frames=frames,stamps=stamps,stream=stream,rows=rows)


def transform(record):
    quat = np.array(record["quaternion_wxyz"])
    r = Rotation.from_quat(quat[[1,2,3,0]]).as_matrix()
    return r,np.array(record["translation_xyz"])


def worker(job):
    file, dest, cfg, truth = job
    result = predict(file,cfg)
    frame1,frame2 = result["frames"]
    stream = result["stream"]
    label = [truth[f,stream] for f in result["frames"]]
    assert result["stamps"] == [v[0] for v in label] and frame2>frame1
    r1,t1 = transform(label[0][1])
    r2,t2 = transform(label[1][1])
    r = r2.T @ r1
    t = r2.T @ (t1-t2)
    baseline = float(np.linalg.norm(t))
    for row in result["rows"]:
        rot, axis = 180.,180.
        if row["valid"]:
            m = np.asarray(row["model"])
            if baseline>0:
                rot,axis = release.evaluate_R_t(r,t,m[:3],m[3])
            else:
                rot = np.degrees(Rotation.from_matrix(r.T@m[:3]).magnitude())
        row.update(rotation=float(rot),translation_axis=float(axis) if baseline>0 else None)
    result.update(sequence=cfg["clip"]["sequence"],participant=cfg["clip"]["participant"],clip=cfg["clip"]["clip"],
                  baseline_m=baseline,reference_rotation_deg=np.degrees(Rotation.from_matrix(r).magnitude()))
    tmp = dest.with_suffix(".partial")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(dest)


def run(a):
    src = Path("outputs/hot3d-matches")/a.sequence
    out = Path("outputs/hot3d-solvers")/a.sequence
    out.mkdir(parents=True,exist_ok=True)
    cfg = json.loads((src/"config.json").read_text())
    assert int((src/"complete").read_text()) == 96
    freeze(out/"config.json",dict(matcher=cfg,opencv=cv2.__version__,source=digest(Path(__file__)),
        refine=digest(Path(refine.__code__.co_filename)),native=digest(Path(estimate_pose_cv2_ransac.__code__.co_filename)),
        sample_size=500,initial_size=5000,threshold_px=1.,far_distance=1e9))
    jobs = []
    with tarfile.open(Path("data/hot3d-clips")/Path(cfg["clip"]["path"]).name,"r:") as tar:
        def read(frame,field):
            return json.loads(tar.extractfile(f"{frame:06d}.{field}").read())
        labels = {}
        for frame in {i+d for i in cfg["anchors"] for d in (0,*cfg["gaps"])}:
            poses, info = read(frame,"cameras.json"),read(frame,"info.json")
            assert info["sequence_id"] == a.sequence
            for stream in cfg["streams"]:
                labels[frame,stream] = info["image_timestamps_ns"][stream],poses[stream]["T_world_from_camera"]
        for stream in cfg["streams"]:
            for i in cfg["anchors"]:
                for gap in cfg["gaps"]:
                    file = src/f"{stream}_{i:03d}_{gap:02d}.npz"
                    dest = out/(file.stem+".json")
                    if dest.exists():
                        continue
                    jobs.append((file,dest,cfg,{(f,stream):labels[f,stream] for f in (i,i+gap)}))
    if a.smoke:
        for task in jobs[:1]:
            worker(task)
        return
    with ProcessPoolExecutor(a.workers) as pool:
        for _ in pool.map(worker,jobs): pass
    assert len(list(out.glob("*_???_??.json"))) == 96
    (out/"complete").write_text("96\n")
    print(a.sequence,96,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequence",required=True)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
