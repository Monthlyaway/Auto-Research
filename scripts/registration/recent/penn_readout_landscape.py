"""Score the predeclared gyro readout grid on B, with no B-dependent deployed choice."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2

from openloris_office import digest,freeze
from penn_camera import GAPS,SENSORS
from penn_gyro_readout import AXES,CACHE,DURATIONS,fit_fixed,geometry,read_pair


def work(job):
    sensor,seq,i,gap,base,dst=job
    pose,obs,_,available,stamps=read_pair(sensor,seq,i,gap)
    assert base["frames"]==[i,i+gap] and base["stamps"]==stamps and base["imu_covered"]==available
    archived={(r["axis"],r["units"]):r for r in base["rows"] if not r["shuffle"]}
    rows=[]
    for axis in AXES:
        for u in DURATIONS:
            if axis=="column" and u==0:continue
            row=archived.get((axis,u))
            if row is not None:
                model=row["model"]
            else:
                m=fit_fixed(pose,geometry(obs,axis,u if available else 0)) if pose is not None else None
                model=m.tolist() if m is not None else None
            rows.append(dict(axis=axis,units=u,model=model))
    tmp=dst.with_suffix(".partial")
    tmp.write_text(json.dumps(dict(frames=[i,i+gap],stamps=stamps,rows=rows,valid=pose is not None,
                                   imu_covered=available.item() if hasattr(available,"item") else available),
                              allow_nan=False)+"\n")
    tmp.replace(dst)


def run(a):
    tag=Path(a.sensor)/a.seq
    src=CACHE/"test"/tag
    assert int((src/"complete").read_text())==288
    cfg=json.loads((src/"config.json").read_text())
    dest=Path("outputs/penn-readout-landscape")/tag
    dest.mkdir(parents=True,exist_ok=True)
    freeze(dest/"config.json",dict(parent=cfg,source=digest(Path(__file__)),fit=digest(Path(fit_fixed.__code__.co_filename)),
                                  durations=DURATIONS,axes=AXES))
    jobs=[]
    for i in cfg["parent"]["parent"]["selection"]["anchors"]:
        for gap in GAPS:
            f=f"{i:06d}_{gap:02d}.json"
            if not (dest/f).exists():
                jobs.append((a.sensor,a.seq,i,gap,json.loads((src/f).read_text()),dest/f))
    with ProcessPoolExecutor(5) as pool:
        for _ in pool.map(work,jobs[:1] if a.smoke else jobs):pass
    if not a.smoke:
        assert len(list(dest.glob("??????_??.json")))==288
        (dest/"complete").write_text("288\n")
    print(tag,"smoke" if a.smoke else 288,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("sensor",choices=SENSORS)
    p.add_argument("seq",choices=("bs","bf"))
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
