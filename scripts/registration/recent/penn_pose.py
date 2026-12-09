"""Estimate PennCOSYVIO two-image poses and score nominal and shifted publisher clocks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from hot3d_pose import predict
from openloris_office import digest,freeze
from penn_camera import Camera,GAPS,OFFSETS,SEQUENCES,SENSORS,camera_poses
from rsvi_solve import release


def solve(job):
    point_path,out,cfg,labels,frames,stamps=job
    obj=predict(point_path,cfg)
    assert obj["frames"]==frames and obj["stamps"]==stamps and obj["stream"]==cfg["selection"]["sensor"]
    scored=[]
    for row in obj["rows"]:
        m=np.asarray(row["model"]) if row["valid"] else None
        for shift,pose in labels:
            r,t=pose[:3,:3],pose[:3,3]
            baseline=np.linalg.norm(t)
            if m is None:rot,axis=180.,180.
            elif baseline>0:rot,axis=release.evaluate_R_t(r,t,m[:3],m[3])
            else:rot,axis=np.rad2deg(Rotation.from_matrix(r.T@m[:3]).magnitude()),None
            scored.append(dict(method=row["method"],shift=shift,baseline_m=baseline,rotation=rot,translation_axis=axis))
    obj["scores"]=scored
    tmp=out.with_suffix(".partial")
    tmp.write_text(json.dumps(obj,allow_nan=False)+"\n")
    tmp.replace(out)


def run(a):
    tag=Path(a.sensor)/a.sequence
    src=Path("outputs/penn-matches")/tag
    out=Path("outputs/penn-solvers")/tag
    out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((src/"config.json").read_text())
    selected=cfg["selection"]
    assert int((src/"complete").read_text())==len(selected["anchors"])*len(GAPS)==288
    assert (selected["sensor"],selected["sequence"])==(a.sensor,a.sequence)
    cam=Camera(a.sensor)
    np.testing.assert_array_equal(cam.extrinsic,selected["body_to_camera"])
    frames=sorted(map(int,selected["times"]))
    times=np.array([selected["times"][str(i)] for i in frames])
    lookup={i:j for j,i in enumerate(frames)}
    gt=[camera_poses(a.sequence,times+shift,cam) for shift in OFFSETS]
    freeze(out/"config.json",dict(matcher=cfg,source=digest(Path(__file__)),geometry=digest(Path(predict.__code__.co_filename)),
            truth_source=digest(Path(camera_poses.__code__.co_filename)),offsets=OFFSETS,workers=a.workers))
    jobs=[]
    for i in selected["anchors"]:
        for gap in GAPS:
            j=i+gap
            file=src/f"{i:06d}_{gap:02d}.npz"
            dest=out/(file.stem+".json")
            if dest.exists():continue
            a1,a2=lookup[i],lookup[j]
            truth=[(s,np.linalg.solve(p[a2],p[a1])) for s,p in zip(OFFSETS,gt,strict=True)]
            jobs.append((file,dest,cfg,truth,[i,j],times[[a1,a2]].tolist()))
    with ProcessPoolExecutor(a.workers) as pool:
        for _ in pool.map(solve,jobs[:1] if a.smoke else jobs):pass
    if not a.smoke:
        assert len(list(out.glob("??????_??.json")))==288
        (out/"complete").write_text("288\n")
    print(tag,"smoke" if a.smoke else 288,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("sensor",choices=SENSORS)
    p.add_argument("sequence",choices=SEQUENCES)
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
