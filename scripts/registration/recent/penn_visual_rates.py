"""Measure camera angular rates from bracketing RGB images in PennCOSYVIO."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import av
import cv2
import numpy as np

from openloris_office import digest, freeze
from penn_camera import Camera, CENTER, ROOT, SEQUENCES, SENSORS
from rsvi_visual import rotation_and_tracks
from tum_timing import tracks

CACHE=Path("outputs/penn-visual-rates")


def run(sensor,seq,smoke):
    src=ROOT/sensor/seq
    tag=Path(sensor)/seq
    sel=json.loads((Path("outputs/penn-frames")/tag/"selection.json").read_text())
    times=np.loadtxt(src/"timestamps.txt")
    video=src/f"seq_{seq}.mp4"
    assert digest(video)==sel["video"] and digest(src/"timestamps.txt")==sel["timestamps"]
    cam=Camera(sensor)
    assert cam.focal==sel["focal"] and len(times)==sel["nominal_count"]
    k=np.array([[cam.focal,0,CENTER],[0,cam.focal,CENTER],[0,0,1.]])
    out=CACHE/tag
    out.mkdir(parents=True,exist_ok=True)
    freeze(out/"config.json",dict(selection=sel,source=digest(Path(__file__)),motion=digest(Path(rotation_and_tracks.__code__.co_filename)),
        tracks=digest(Path(tracks.__code__.co_filename)),opencv=cv2.__version__,av=av.__version__))
    neighbors={}
    for name,date in sel["times"].items():
        i=int(name)
        assert times[i]==date
        if not (out/f"{i:06d}.json").exists():
            neighbors[i]=(max(i-1,0),min(i+1,len(times)-1))
    if smoke and neighbors:
        i=min(neighbors)
        neighbors={i:neighbors[i]}
    needed={j for pair in neighbors.values() for j in pair}
    end={}
    for i,(left,right) in neighbors.items():end.setdefault(right,[]).append(i)
    images={}
    with av.open(str(video),options={"ignore_editlist":"1"}) as container:
        stream=container.streams.video[0]
        stream.thread_type="AUTO"
        stream.thread_count=3
        for j,frame in enumerate(container.decode(stream)):
            if not neighbors:break
            if j in needed:
                tic=perf_counter()
                raw=frame.to_ndarray(format="bgr24")
                im=cv2.cvtColor(cv2.remap(raw,cam.map,None,cv2.INTER_LINEAR),cv2.COLOR_BGR2GRAY)
                images[j]=im,1000*(perf_counter()-tic)
            for i in end.get(j,()):
                left,right=neighbors.pop(i)
                cv2.setRNGSeed(4700+i)
                tic=perf_counter()
                ns=np.rint(times[[left,right]]*1e9).astype(np.int64)
                omega,flow=rotation_and_tracks(*ns,images[left][0],images[right][0],k)
                ms=1000*(perf_counter()-tic)
                # gyro() expresses physical camera motion. Optical bearings rotate with opposite sign.
                rate=-omega if omega is not None else np.zeros(3)
                freeze(out/f"{i:06d}.json",dict(frame=i,stamp=float(times[i]),neighbors=[left,right],stamps=times[[left,right]].tolist(),
                    camera_rate_rad_s=rate.tolist(),valid=omega is not None,tracks=0 if flow is None else len(flow[1]),
                    rate_ms=ms,remap_ms=images[left][1]+images[right][1]))
            images.pop(j-2,None)
    assert not neighbors
    if not smoke:
        assert {int(p.stem) for p in out.glob("[0-9]*.json")}==set(map(int,sel["times"]))
        (out/"complete").write_text(f"{len(sel['times'])}\n")
    print(sensor,seq,"smoke" if smoke else len(sel["times"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("sensor",choices=SENSORS)
    p.add_argument("sequence",choices=SEQUENCES)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    cv2.setNumThreads(1)
    run(args.sensor,args.sequence,args.smoke)
