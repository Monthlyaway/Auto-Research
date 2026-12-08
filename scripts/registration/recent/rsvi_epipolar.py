"""Measure row-dependent pose timing on rolling and global TUM-RSVI point tracks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from confirmation import write_rows
from tum_row_time import Trajectory
from tum_timing import tracks

ROW_SECONDS = 29.4737e-6
MODES = ("zero", "center", "nominal", "reverse", "double")
GAP = 3
MIN_BASELINE = 0.001


def calibration(cfg):
    fx, fy, cx, cy = cfg["intrinsics"]
    k = np.array([[fx,0,cx],[0,fy,cy],[0,0,1]], dtype=float)
    imu_from_cam = np.linalg.inv(np.asarray(cfg["T_cam_imu"]))
    return k, np.asarray(cfg["distortion_coeffs"]), imu_from_cam


def rays(points, k, coeff):
    xy = cv2.fisheye.undistortPoints(points[:,None].astype(np.float64), k, coeff)
    return np.column_stack((xy[:,0], np.ones(len(xy))))


def sensor_offset(y, mode):
    if mode == "zero":
        return np.zeros_like(y)
    center = np.full_like(y, 511.5)
    if mode == "center":
        return center * ROW_SECONDS
    slope = {"nominal":1, "reverse":-1, "double":2}[mode]
    return (center + slope * (y - center)) * ROW_SECONDS


def pose(trajectory, imu_from_cam, times):
    rot, pos = trajectory.pose(times)
    return rot * Rotation.from_matrix(imu_from_cam[:3,:3]), pos + rot.apply(imu_from_cam[:3,3])


def distances(trajectory, imu_from_cam, k, ta, tb, x, y):
    ra, pa = pose(trajectory, imu_from_cam, ta)
    rb, pb = pose(trajectory, imu_from_cam, tb)
    rel = rb.inv() * ra
    t = rb.inv().apply(pa - pb)
    baseline = np.linalg.norm(t, axis=1)
    line_b = np.cross(t, rel.apply(x))
    line_a = rel.inv().apply(np.cross(y,t))
    # Sampson distance in rectified pinhole pixels. The time of each observed
    # physical row is held fixed when normalizing the two epipolar lines.
    normal = np.linalg.norm(np.column_stack((line_a[:,:2] / k.diagonal()[:2],
                                               line_b[:,:2] / k.diagonal()[:2])), axis=1)
    dot = (y * line_b).sum(1)
    d = np.divide(np.abs(dot), normal, out=np.full(len(y), np.nan), where=normal>1e-12)
    return d, baseline


def read_inputs(root):
    poses = np.genfromtxt(root/"dso/gt_imu.csv", comments="#", delimiter=",", dtype=str)
    base = int(poses[0,0])
    secs = (poses[:,0].astype(np.int64)-base).astype(float)*1e-9
    state = np.column_stack((secs, poses[:,[1,2,3,5,6,7,4]].astype(float)))
    names = {}
    for cam in ("cam0", "cam1"):
        data = np.genfromtxt(root/"mav0"/cam/"data.csv", delimiter=",", dtype=str)
        ts = data[:,0].astype(np.int64)
        if np.any(np.diff(ts)<=0) or not all(x==str(t)+".png" for x,t in zip(data[:,1],ts)):
            raise ValueError(cam)
        names[cam] = data[:,1]
        if cam == "cam0":
            stamps = ts
        else:
            np.testing.assert_array_equal(ts, stamps)
    return Trajectory(state), (stamps-base).astype(float)*1e-9, names


def rows(a, folder, seq, cfg, traj, times, names):
    n = 0
    for i in range(0,len(times)-GAP,GAP+1):
        j = i + GAP
        batch = []
        for cam in ("cam0","cam1"):
            k, coeff, ic = calibration(cfg[cam])
            ims = []
            for idx in (i,j):
                im = cv2.imread(str(folder/"mav0"/cam/"data"/names[cam][idx]),cv2.IMREAD_GRAYSCALE)
                if im is None or im.shape != (1024,1280):
                    raise ValueError((seq,cam,idx))
                ims.append(im)
            track = tracks(*ims)
            if track is None or len(track[0])<12:
                break
            p,q = [v.astype(float) for v in track]
            x,y = rays(p,k,coeff), rays(q,k,coeff)
            qs = [(times[i]+sensor_offset(p[:,1],m), times[j]+sensor_offset(q[:,1],m)) for m in MODES]
            keep = np.logical_and.reduce([traj.available(ts) for pair in qs for ts in pair])
            keep &= np.isfinite(x).all(1) & np.isfinite(y).all(1)
            if keep.sum()<12:
                break
            p,q,x,y = [z[keep] for z in (p,q,x,y)]
            values = [distances(traj,ic,k,ta[keep],tb[keep],x,y) for ta,tb in qs]
            baseline = values[0][1]
            mask = np.logical_and.reduce([np.isfinite(d) & (b>=MIN_BASELINE) for d,b in values])
            if mask.sum()<12:
                break
            outer = np.abs(p[:,1]-511.5)>=256
            for mode,(err,_) in zip(MODES,values):
                for zone,z in (("all", mask),("outer",mask & outer),("middle",mask & ~outer)):
                    if z.any():
                        batch.append(dict(sequence=seq,camera=cam,source=i,target=j,
                                          source_frame=names[cam][i],target_frame=names[cam][j],
                                          model=mode,zone=zone,tracks=int(z.sum()),
                                          verified=len(track[0]), baseline_m=np.median(baseline[z]),
                                          flow_px=np.median(np.linalg.norm(q[z]-p[z],axis=1)),
                                          median_px=np.median(err[z]), mean_px=np.mean(err[z])))
        else:
            yield from batch
            n += 1
            if a.smoke and n==3:
                return
    if n==0:
        raise ValueError(("No supported joint camera pairs",seq))


def run(a):
    folder = a.root / f"dataset-seq{a.sequence}"
    manifest = json.loads((folder/"manifest.json").read_text())
    calib = folder / "dso/camchain.yaml"
    cfg = yaml.safe_load(calib.read_text())
    if cfg != yaml.safe_load((a.root/"calibration.yaml").read_text()):
        raise ValueError("Calibration differs from linked dataset calibration")
    tr, times, names = read_inputs(folder)
    a.output.mkdir(parents=True,exist_ok=True)
    dst = a.output/f"seq{a.sequence}.csv"
    meta = dict(sequence=a.sequence,archive=manifest,smoke=a.smoke,opencv=cv2.__version__,
                calibration_sha=sha256(calib.read_bytes()).hexdigest(),
                source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
                synchronized_rgb=len(times), trajectory_samples=len(tr.ts),
                row_seconds=ROW_SECONDS, gap=GAP, stride=GAP+1, min_baseline_m=MIN_BASELINE)
    out = dst.with_suffix(".json")
    if out.exists() and json.loads(out.read_text())!=meta:
        raise ValueError(out)
    if not dst.exists():
        write_rows(dst, rows(a,folder,a.sequence,cfg,tr,times,names))
    out.write_text(json.dumps(meta,indent=2)+"\n")
    print(a.sequence, len(times), flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--sequence",type=int,choices=range(1,11),required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    run(p.parse_args())
