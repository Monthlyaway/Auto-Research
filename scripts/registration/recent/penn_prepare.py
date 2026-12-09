"""Select timestamp-supported frame pairs, rectify images, and audit reference projections."""
import argparse
import json
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

from fetch_penncosyvio import digest,ROOT
from openloris_office import freeze
from penn_camera import Camera,GAPS,SEQUENCES,SENSORS,SIZE,WH,camera_poses,pose_times,select


def center(corners):
    xy=np.c_[corners.reshape(4,2),np.ones(4)]
    cross=np.cross(np.cross(xy[0],xy[2]),np.cross(xy[1],xy[3]))
    return cross[:2]/cross[2]


def run(a):
    seq,sensor=a.sequence,a.sensor
    src=ROOT/sensor/seq
    out=Path("outputs/penn-frames")/sensor/seq
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((src.parent/"manifest.json").read_text())
    timestamps=src/"timestamps.txt"
    video=src/f"seq_{seq}.mp4"
    for path in (video,timestamps):assert digest(path)==manifest["files"][str(path.relative_to(ROOT))]
    cam=Camera(sensor)
    test=cam.roundtrip_error()
    assert test<.005
    times=np.loadtxt(timestamps)
    anchors,pool=select(times,np.loadtxt(pose_times(seq),usecols=0))
    all_frames=sorted({int(i+d) for i in anchors for d in (0,*GAPS)})
    dates={str(i):float(times[i]) for i in all_frames}
    freeze(out/"selection.json",dict(sequence=seq,sensor=sensor,gaps=GAPS,anchors=anchors.tolist(),times=dates,eligible=pool,
        size=SIZE,focal=cam.focal,calibration=manifest["calibration_and_labels"],video=manifest["files"][str(video.relative_to(ROOT))],
        timestamps=digest(timestamps),nominal_count=len(times),roundtrip_px=test,body_to_camera=cam.extrinsic.tolist(),
        source=digest(Path(__file__)),projection=digest(Path(Camera.raw.__code__.co_filename))))
    # Test-frame labels are used only by the separate scorer.
    audit=seq in ("as","af")
    if audit:
        tagfile=ROOT/"tools/misc/tags.txt"
        assert digest(tagfile)=="655fd09462b687f29774786b4ee10dd677600b4355ff1665ee7adf5a265c03da"
        tags={int(r[0]):.001*r[2:5] for r in np.loadtxt(tagfile)}
        poses=camera_poses(seq,times[anchors],cam)
        audit_poses=dict(zip(anchors,poses,strict=True))
        detector=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11))
    rows=[]; selected=set(all_frames); pts=[]
    with av.open(str(video),options={"ignore_editlist":"1"}) as container:
        stream=container.streams.video[0]
        stream.thread_type="AUTO"
        stream.thread_count=3
        for i,frame in enumerate(container.decode(stream)):
            pts.append(float(frame.pts*frame.time_base))
            if i not in selected:continue
            raw=frame.to_ndarray(format="bgr24")
            assert tuple(raw.shape[1::-1])==tuple(WH)
            dst=out/f"{i:06d}.png"
            if not dst.exists():
                im=cv2.remap(raw,cam.map,None,cv2.INTER_LINEAR)
                tmp=dst.with_suffix(".partial.png")
                assert cv2.imwrite(str(tmp),im)
                tmp.replace(dst)
            if audit and i in audit_poses:
                corners,ids,_=detector.detectMarkers(cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY))
                pose=audit_poses[i]
                for square,label in zip(corners,ids.ravel() if ids is not None else [],strict=True):
                    if label not in tags:continue
                    v=pose[:3,:3].T@(tags[label]-pose[:3,3])
                    obs=center(square)
                    proj=cam.raw(v[:2]/v[2])
                    rows.append(dict(frame=i,timestamp=times[i],tag=int(label),depth=v[2],obs_x=obs[0],obs_y=obs[1],
                                     proj_x=proj[0],proj_y=proj[1],error_px=float(np.linalg.norm(obs-proj))))
    assert len(pts)==len(times),(sensor,seq,"decoded frames/timestamps",len(pts),len(times))
    assert np.all(np.diff(pts)>0)
    slope,offset=np.polyfit(pts,times,1)
    residual=times-(np.array(pts)*slope+offset)
    freeze(out/"clock.json",dict(decoder="PyAV",version=av.__version__,ignore_editlist=True,frames=len(pts),
           pts_first=pts[0],pts_last=pts[-1],slope=slope,intercept=offset,max_abs_seconds=float(np.max(abs(residual))),
           rms_seconds=float(np.sqrt(np.mean(residual**2)))))
    assert np.max(abs(residual))<.012,(sensor,seq,"nonuniform PTS mismatch",np.max(abs(residual)))
    if audit:
        d=pd.DataFrame(rows)
        d.to_csv(out/"tag_audit.csv",index=False)
        print("tag checks",sensor,seq,len(d),dict(d.error_px.quantile([.5,.9])) if len(d) else {},flush=True)
    assert len(list(out.glob("??????.png")))==len(all_frames)
    (out/"complete").write_text(str(len(all_frames))+"\n")
    print(sensor,seq,len(pts),len(all_frames),cam.focal,test,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("sensor",choices=SENSORS)
    p.add_argument("sequence",choices=SEQUENCES)
    cv2.setNumThreads(1)
    run(p.parse_args())
