"""Verify the exact public ScanNet-1500 evaluation assets shipped by the matchers."""
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import tarfile

import numpy as np
from fetch_sintel import resume

ROOT=Path("data/scannet1500")
BASE="https://github.com/Parskatt/storage/releases/download/scannet1500/"
FILES=(("test.npz",71687,"b982b9c1f762e7d31af552ecc1ccf1a6add013197f74ec69c84a6deaa6f580ad"),
       ("scannet_test_1500.tar",1097185280,"d29494a1cdbb0f51b4a4687c34d8693fc86c8d2022cb860515b9ecf8cf08a12c"))


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    manifest={}
    for name,size,sha in FILES:
        dest=ROOT/name
        if not dest.exists():
            src=dest.with_suffix(dest.suffix+".part")
            resume(BASE+name,src,size)
        else:src=dest
        with src.open("rb") as f:
            assert src.stat().st_size==size and file_digest(f,"sha256").hexdigest()==sha
        if src!=dest:src.replace(dest)
        manifest[name]=dict(url=BASE+name,bytes=size,sha256=sha)
    with np.load(ROOT/"test.npz") as data:
        pairs=data["name"]
        assert len(pairs)==1500 and len(data["rel_pose"])==1500
    wanted=set()
    for scene,_,a,b in pairs:
        prefix=Path(f"scene0{scene}_00")
        wanted.update([prefix/"color"/f"{a}.jpg",prefix/"color"/f"{b}.jpg",prefix/"intrinsic/intrinsic_color.txt"])
    seen=set()
    with tarfile.open(ROOT/"scannet_test_1500.tar","r:") as archive:
        for member in archive:
            parts=Path(member.name).parts
            if not member.isfile() or len(parts)<2:continue
            assert ".." not in parts and not Path(member.name).is_absolute()
            rel=Path(*parts[1:])
            if rel not in wanted:continue
            assert rel not in seen
            seen.add(rel)
            dst=ROOT/"scans_test"/rel
            dst.parent.mkdir(parents=True,exist_ok=True)
            tmp=dst.with_suffix(".partial")
            with tmp.open("wb") as out, archive.extractfile(member) as src:
                shutil.copyfileobj(src,out)
            assert tmp.stat().st_size==member.size
            tmp.replace(dst)
    assert seen==wanted,(len(seen),len(wanted))
    manifest.update(pairs=1500,scenes=len(set(pairs[:,0])),files=len(seen))
    tmp=ROOT/"manifest.partial"
    tmp.write_text(json.dumps(manifest,indent=2)+"\n")
    tmp.replace(ROOT/"manifest.json")
    print(manifest,flush=True)


if __name__=="__main__":main()
