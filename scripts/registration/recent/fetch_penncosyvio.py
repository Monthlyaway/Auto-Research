"""Resume the publisher's two rolling camera archives and pin their calibration and labels."""
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

from fetch_sintel import resume

ROOT=Path("data/penncosyvio")
BASE="https://visiondata.cis.upenn.edu/penncosyvio/tarfiles/"
REV="b178edf7b103bbec6dfb34b494df8bdff7681eeb"
GIT="https://raw.githubusercontent.com/daniilidis-group/penncosyvio/"+REV+"/"
SIZES={"tango_bottom":923617280,"c2":2937067520}
FILES={
    "tools/intrinsic_calibration/cc.mat":"0ec5d5c074da57c086eb762429e51781afd0ffba5d31f58c3d83e913bb724e55",
    "tools/misc/extrinsic_calibration.txt":"735ca3700312b1405c230149805351f49a429bdea63b1c2a47ff28f8126390a2",
    "tools/matlab/ocam_undistort_map.m":"efbc21f7544bda2aea81f2baebe06c84c4e03c33b6447058021e51d2f408c5d8",
    "data/ground_truth/as/pose.txt":"bf1535a6376da72f7f5577c97065598bd548c44a60966599ef0bc5544209bb95",
    "data/ground_truth/af/pose.txt":"ffff4edec2d21ec3a74355d1df4216c0e1bae0197a20c7fee1a02d6eac1dfc2f",
    "data/ground_truth/bs/pose.txt":"d243f95b22dffbb1891b2152a477dd60175ea15b43d7c33d41dca3fadcb75f73",
    "data/ground_truth/bf/pose.txt":"b2f39e8d99b8b70a1c8ab5bedc1486abd86fd2afdadf4e9256a59048efb0df21"}


def digest(path):
    with path.open("rb") as f:return file_digest(f,"sha256").hexdigest()


def fetch():
    extra={"tools/misc/tags.txt":"655fd09462b687f29774786b4ee10dd677600b4355ff1665ee7adf5a265c03da"}
    for key,sha in (FILES|extra).items():
        path=ROOT/key
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            tmp=path.with_suffix(".part")
            subprocess.run(["curl","-fsSL","--retry","5","--retry-all-errors","--proxy","http://127.0.0.1:7897",GIT+key,"-o",str(tmp)],check=True)
            assert digest(tmp)==sha
            tmp.replace(path)
        assert digest(path)==sha
    for sensor,size in SIZES.items():
        archive=ROOT/(sensor+".tar")
        url=BASE+archive.name
        if not archive.exists():
            part=archive.with_suffix(".tar.part")
            resume(url,part,size)
            assert part.stat().st_size==size
            part.replace(archive)
        assert archive.stat().st_size==size
        hashes={}
        with tarfile.open(archive,"r:") as tar:
            for item in tar:
                parts=Path(item.name).parts
                if not item.isfile() or len(parts)!=3 or parts[0]!=sensor or parts[1] not in ("as","af","bs","bf"):continue
                if parts[2] not in ("timestamps.txt",f"seq_{parts[1]}.mp4"):continue
                assert item.name not in hashes
                path=ROOT/item.name
                path.parent.mkdir(exist_ok=True,parents=True)
                if not path.exists() or path.stat().st_size!=item.size:
                    tmp=path.with_suffix(".partial")
                    with tmp.open("wb") as dst,tar.extractfile(item) as src:shutil.copyfileobj(src,dst)
                    assert tmp.stat().st_size==item.size
                    tmp.replace(path)
                hashes[item.name]=digest(path)
        assert len(hashes)==8,(sensor,hashes)
        meta=dict(url=url,size=size,archive_sha256=digest(archive),files=hashes,calibration_and_labels=FILES,revision=REV)
        path=ROOT/sensor/"manifest.json"
        if path.exists():assert json.loads(path.read_text())==meta
        else:
            tmp=path.with_suffix(".partial")
            tmp.write_text(json.dumps(meta,indent=2)+"\n")
            tmp.replace(path)
        print(sensor,size,meta["archive_sha256"],flush=True)


if __name__=="__main__":fetch()
