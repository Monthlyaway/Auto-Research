"""Fetch the RoMa v2 MegaDepth release and extract only official pair images."""
import json
import shutil
import tarfile
from hashlib import file_digest
from pathlib import Path

import numpy as np

from fetch_sintel import resume

ROOT = Path("data/megadepth")
BASE = "https://github.com/Parskatt/storage/releases/download/mega1500/"


def run():
    ROOT.mkdir(parents=True,exist_ok=True)
    files=json.loads(Path(__file__).with_name("mega1500_assets.json").read_text())
    paths=set()
    pairs=0
    for item in files:
        name=item["name"]
        dst=ROOT/name
        src=dst if dst.is_file() else dst.with_suffix(dst.suffix+".part")
        if src!=dst:
            resume(BASE+name,src,item["bytes"])
        with src.open("rb") as f:
            assert file_digest(f,"sha256").hexdigest()==item["sha256"] and src.stat().st_size==item["bytes"]
        if src!=dst:
            src.replace(dst)
        if name.endswith(".npz"):
            with np.load(dst,allow_pickle=True) as z:
                for pair in z["pair_infos"]:
                    paths.update(z["image_paths"][j] for j in pair[0])
                    pairs+=1
        print(name,"verified",flush=True)
    assert pairs==1500
    seen=set()
    with tarfile.open(ROOT/"megadepth_test_1500.tar","r:") as archive:
        for member in archive:
            if not member.isfile():
                continue
            name=Path(member.name)
            assert not name.is_absolute() and ".." not in name.parts
            if "Undistorted_SfM" not in name.parts:
                continue
            rel=Path(*name.parts[name.parts.index("Undistorted_SfM"):])
            if str(rel) not in paths:
                continue
            assert str(rel) not in seen
            seen.add(str(rel))
            p=ROOT/rel
            p.parent.mkdir(parents=True,exist_ok=True)
            tmp=p.with_suffix(".partial")
            with archive.extractfile(member) as src,tmp.open("wb") as out:
                shutil.copyfileobj(src,out)
            assert tmp.stat().st_size==member.size
            tmp.replace(p)
    assert seen==paths,(len(seen),len(paths),list(paths-seen)[:3])
    tmp=ROOT/"manifest.partial"
    tmp.write_text(json.dumps(dict(files=files,images=len(seen),pairs=pairs),indent=2)+"\n")
    tmp.replace(ROOT/"manifest.json")
    print(pairs,len(paths),flush=True)


if __name__=="__main__":
    run()
