"""Calibrate visual readout using cross-fitted residuals, then predict with frozen rates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from openloris_office import digest, freeze
from penn_camera import GAPS, SEQUENCES, SENSORS
from penn_gyro_readout import CACHE as INERTIAL, DURATIONS, fit_fixed, geometry, read_pair, residual
from penn_visual_rates import CACHE as RATES

ROOT=Path("outputs/penn-visual-readout")
SOURCES=("neighbor","two_frame")


def work(job):
    sensor,seq,i,gap,choices,stage,dst=job
    start,obs,tile,_,stamps=read_pair(sensor,seq,i,gap,with_gyro=False)
    pair=[i,i+gap]
    records=[json.loads((RATES/sensor/seq/f"{f:06d}.json").read_text()) for f in pair]
    assert [r["frame"] for r in records]==pair and [r["stamp"] for r in records]==stamps
    inter=-Rotation.from_matrix(start[:3]).as_rotvec()/(stamps[1]-stamps[0]) if start is not None else np.zeros(3)
    sources=dict(neighbor=np.array([r["camera_rate_rad_s"] for r in records]),two_frame=np.tile(inter,(2,1)))
    rates_available=[r["valid"] for r in records]
    rows=[]
    for name,source,u,shuffle in choices:
        tic=perf_counter()
        full=geometry((*obs[:3],sources[source],*obs[4:]),"row",u,shuffle)
        row=dict(name=name,source=source,units=u,shuffle=shuffle)
        if stage=="calibrate":
            loss=None
            if start is not None and (np.bincount(tile,minlength=2)>=8).all():
                errors=np.empty(len(tile))
                for k in (0,1):
                    keep=tile!=k
                    m=fit_fixed(start,[v[keep] for v in full])
                    errors[~keep]=residual(m[:3],m[3],*[v[~keep] for v in full])
                loss=float(np.log1p(errors**2).mean())
            row["loss"]=loss
        else:
            m=fit_fixed(start,full) if start is not None else None
            row["model"]=m.tolist() if m is not None else None
        rows.append(dict(row,fit_ms=1000*(perf_counter()-tic)))
    freeze(dst,dict(pair=pair,stamps=stamps,valid=start is not None,rows=rows,neighbor_valid=rates_available,
                    input_frames=sorted(set(pair+[j for r in records for j in r["neighbors"]])),
                    neighbor_rates=sources["neighbor"].tolist(),constant_rate=inter.tolist(),
                    times_ms=[{k:r[k] for k in ("remap_ms","rate_ms")} for r in records]))


def choose(sensor):
    curves={}
    for seq in ("as","af"):
        folder=ROOT/"calibrate"/sensor/seq
        assert int((folder/"complete").read_text())==96
        losses={src:{str(u):[] for u in DURATIONS} for src in SOURCES}
        for f in folder.glob("??????_15.json"):
            for r in json.loads(f.read_text())["rows"]:
                if r["loss"] is not None:
                    losses[r["source"]][str(r["units"])].append(r["loss"])
        assert len({len(v) for settings in losses.values() for v in settings.values()})==1
        curves[seq]={src:{u:dict(n=len(v),mean=float(np.mean(v))) for u,v in settings.items()} for src,settings in losses.items()}
    best={}
    for src in SOURCES:
        best[src]=min(DURATIONS,key=lambda u:(np.mean([curves[s][src][str(u)]["mean"] for s in ("as","af")]),abs(u),u))
    freeze(ROOT/"calibrate"/sensor/"selection.json",dict(curves=curves,best=best))
    return best


def run(a):
    sensor,seq=a.sensor,a.sequence
    folder=RATES/sensor/seq
    cfg=json.loads((folder/"config.json").read_text())
    sel=cfg["selection"]
    assert int((folder/"complete").read_text())==len(sel["times"])
    out=ROOT/a.stage/sensor/seq
    out.mkdir(parents=True,exist_ok=True)
    if a.stage=="calibrate":
        assert seq in ("as","af")
        choices=[(f"{src}_{u}",src,u,False) for src in SOURCES for u in DURATIONS]
        gaps=(15,)
    else:
        best=choose(sensor)
        axis,imu_duration=json.loads((INERTIAL/"calibrate"/sensor/"selection.json").read_text())["row"]
        assert axis=="row"
        choices=[("central","neighbor",0,False),("neighbor_gyro_duration","neighbor",imu_duration,False)]
        for src in SOURCES:
            choices.extend([(src,src,best[src],False),(src+"_reverse",src,-best[src],False),(src+"_shuffle",src,best[src],True)])
        gaps=GAPS
    freeze(out/"config.json",dict(rates=cfg,precision=json.loads((Path("outputs/penn-precision")/sensor/seq/"config.json").read_text()),
           code=digest(Path(__file__)),geometry=digest(Path(geometry.__code__.co_filename)),choices=choices))
    jobs=[]
    for i in sel["anchors"]:
        for gap in gaps:
            dst=out/f"{i:06d}_{gap:02d}.json"
            if not dst.exists():jobs.append((sensor,seq,i,gap,choices,a.stage,dst))
    if a.smoke:
        if jobs:work(jobs[0])
    else:
        with ProcessPoolExecutor(4) as pool:
            for _ in pool.map(work,jobs):pass
        count=96*len(gaps)
        assert len(list(out.glob("??????_??.json")))==count
        (out/"complete").write_text(f"{count}\n")
    print(a.stage,sensor,seq,"smoke" if a.smoke else "complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("calibrate","test"))
    p.add_argument("sensor",choices=SENSORS)
    p.add_argument("sequence",choices=SEQUENCES)
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
