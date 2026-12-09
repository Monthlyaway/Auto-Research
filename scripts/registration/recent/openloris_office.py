"""Prepare calibrated OpenLORIS color pairs with independent OptiTrack pose targets."""
import argparse
from contextlib import contextmanager
from hashlib import file_digest, sha256
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from fetch_openloris import FILES

GAPS = (1,5,15,30)
OFFSETS = {"nominal":0., "early":-1/60, "late":1/60}
COLOR = "d400_color_optical_frame"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def freeze(path, value):
    serialized = json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n"
    if path.exists():
        if path.read_text() != serialized:
            raise ValueError(f"Changed protocol or inputs at {path}")
        return
    tmp = path.with_suffix(".partial")
    tmp.write_text(serialized)
    tmp.replace(path)


def extract(a):
    archive = a.assets/FILES[1][0]
    manifest = json.loads((a.assets/"manifest.json").read_text())
    assert manifest[archive.name]["sha256"] == FILES[1][2] and archive.stat().st_size == FILES[1][1]
    seq = f"office1-{a.sequence}"
    root = a.data/seq
    a.data.mkdir(exist_ok=True,parents=True)
    marker = root/"verified.json"
    if marker.exists():
        assert json.loads(marker.read_text())["outer_sha256"] == FILES[1][2]
        return
    with tarfile.open(archive,"r:") as tar:
        member = tar.getmember(seq+".7z")
        assert member.isfile() and member.size == manifest[archive.name]["members"][member.name]
        tmp = a.data/(seq+".7z")
        with tmp.open("wb") as f, tar.extractfile(member) as source:
            shutil.copyfileobj(source,f)
    # Keep only the camera, calibration and truth used by this experiment.
    wanted = ["color","color.txt","groundtruth.txt","sensors.yaml","trans_matrix.yaml"]
    subprocess.run([a.bsdtar,"xf",str(tmp.resolve()),"-C",str(a.data.resolve()),*[f"{seq}/{k}" for k in wanted]],check=True)
    freeze(marker,dict(outer_sha256=FILES[1][2],inner_sha256=digest(tmp),members=wanted))
    tmp.unlink()


@contextmanager
def storage(path):
    handle=cv2.FileStorage(str(path),cv2.FILE_STORAGE_READ)
    try:
        assert handle.isOpened()
        yield handle
    finally:
        handle.release()


def calibration(root):
    with storage(root/"sensors.yaml") as sensors:
        color = sensors.getNode(COLOR)
        width,height = [int(color.getNode(k).real()) for k in ("width","height")]
        fx,cx,fy,cy = color.getNode("intrinsics").mat().ravel()
        assert color.getNode("model").string()=="pinhole" and color.getNode("distortion_model").string()=="radial-tangential"
        dist = color.getNode("distortion_coefficients").mat().ravel()
        assert width==848 and height==480 and np.all(dist==0) and fx>width/2 and fy>height
        k = np.array([[fx,0.,cx],[0.,fy,cy],[0.,0.,1.]])
    with storage(root/"trans_matrix.yaml") as frames:
        transforms = frames.getNode("trans_matrix")
        matrices=[]
        for i in range(transforms.size()):
            entry=transforms.at(i)
            if entry.getNode("parent_frame").string()=="base_link" and entry.getNode("child_frame").string()==COLOR:
                matrices.append(entry.getNode("matrix").mat())
        base_from_color, = matrices
    r=base_from_color[:3,:3]
    np.testing.assert_allclose(r@r.T,np.eye(3),atol=1e-6)
    np.testing.assert_allclose(np.linalg.det(r),1.,atol=1e-6)
    np.testing.assert_array_equal(base_from_color[3],[0,0,0,1])
    return k,base_from_color,(width,height)


def poses(truth,times,base_from_color):
    stamp=truth[:,0]
    assert np.all(np.diff(stamp)>0)
    j=np.searchsorted(stamp,times,side="right").clip(1,len(stamp)-1)
    valid=(times>=stamp[0]) & (times<=stamp[-1]) & ((stamp[j]-stamp[j-1])<=.05)
    query=times.clip(stamp[0],stamp[-1])
    poses=np.tile(np.eye(4),(len(times),1,1))
    poses[:,:3,3]=np.column_stack([np.interp(query,stamp,truth[:,col]) for col in (1,2,3)])
    interp=Slerp(stamp-stamp[0], Rotation.from_quat(truth[:,4:]))
    poses[:,:3,:3]=interp(query-stamp[0]).as_matrix()
    return poses@base_from_color,valid


def prepare(a):
    seq=f"office1-{a.sequence}"
    root=a.data/seq
    out=a.output/seq
    out.mkdir(parents=True,exist_ok=True)
    k,extr,size=calibration(root)
    zip_path=a.assets/"groundtruth.zip"
    assert digest(zip_path)==FILES[0][2]
    with ZipFile(zip_path) as z:
        traj=z.read(f"per-sequence/{seq}/groundtruth.txt")
        assert traj==(root/"groundtruth.txt").read_bytes()
        assert b"frame: base_link" in z.read("per-scene/gt_office_1.txt").splitlines()[:4]
    truth=np.loadtxt(root/"groundtruth.txt")
    index=[line.split() for line in (root/"color.txt").read_text().splitlines() if line.strip() and not line.startswith("#")]
    stamps=np.array([float(s) for s,_ in index])
    assert np.all(np.diff(stamps)>0) and all(n==f"color/{s}.png" for s,n in index)
    assert np.isfinite(truth).all() and truth.shape[1]==8
    world={label:poses(truth,stamps+offset,extr) for label,offset in OFFSETS.items()}
    starts=np.arange(len(stamps)-max(GAPS))
    for gap in (0,*GAPS):
        starts=starts[world["nominal"][1][starts+gap]]
    assert len(starts)>=64
    sources=[int(chunk[(len(chunk)-1)//2]) for chunk in np.array_split(starts,64)]
    pairs,targets=[],[]
    for source in sources:
        for gap in GAPS:
            target=source+gap
            images=[index[i][1] for i in (source,target)]
            assert all((root/name).is_file() for name in images)
            pair=dict(source=source,target=target,gap=gap,images=images,stamps=[index[i][0] for i in (source,target)])
            pairs.append(pair)
            gt={}
            for label,(p,valid) in world.items():
                if valid[source] and valid[target]:
                    rel=np.linalg.solve(p[target],p[source])
                    np.testing.assert_allclose(p[target]@rel,p[source],atol=1e-10)
                    gt[label]=rel.tolist()
                else: gt[label]=None
            targets.append(gt)
    assert len(set(tuple(v["images"]) for v in pairs))==256
    freeze(out/"selection.json",dict(sequence=seq,pairs=pairs,k=k.tolist(),size=size,base_from_color=extr.tolist(),
           candidate_anchors=len(starts),images=len(index),mocap_samples=len(truth),code_sha=digest(Path(__file__)),
           calibration={name:digest(root/name) for name in ("color.txt","sensors.yaml","trans_matrix.yaml")},
           trajectory_sha=sha256(traj).hexdigest(),public_tar_sha256=FILES[1][2]))
    freeze(out/"targets.json",dict(offset_seconds=OFFSETS,relative=targets))
    names=sorted({name for row in pairs for name in row["images"]})
    (out/"files.txt").write_text("".join(f"{seq}/{n}\n" for n in names))
    print(seq,len(index),len(truth),len(names),len(pairs),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["extract","prepare"])
    p.add_argument("--sequence",type=int,choices=range(1,8),required=True)
    p.add_argument("--assets",type=Path,default=Path("data/openloris"))
    p.add_argument("--data",type=Path,default=Path("data/openloris-color"))
    p.add_argument("--output",type=Path,default=Path("outputs/openloris-rs"))
    p.add_argument("--bsdtar",default="/home/agiuser/miniconda3/bin/bsdtar")
    args=p.parse_args()
    (extract if args.stage=="extract" else prepare)(args)
