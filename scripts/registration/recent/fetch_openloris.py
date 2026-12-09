"""Acquire the publisher's complete seven OptiTrack office traversals and trajectories."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
from zipfile import ZipFile
import tarfile

from fetch_sintel import resume

BASE = "https://huggingface.co/datasets/shixuesong/openloris-scene/resolve/cbc03108723d08322b23d0338680bffa9404cce9/package/"
FILES = (
    ("groundtruth.zip",11076559,"07564d7ed3d6739585002afa12bcf481cc0e9e358fc64efd5e658e2c994bdc3b"),
    ("office1-1_7-package.tar",10618337280,"2a610f040aaf4939b7104fe8fe8c60de82bcf641c6d04d7263de751147f6ff22"),
)


def fetch(root):
    root.mkdir(exist_ok=True,parents=True)
    manifest = {}
    for name,size,expected in FILES:
        path = root/name
        part = path.with_suffix(path.suffix+".part")
        if not path.exists():
            resume(BASE+name,part,size)
        current = path if path.exists() else part
        assert current.stat().st_size == size
        with current.open("rb") as stream:
            if file_digest(stream,"sha256").hexdigest() != expected:
                raise ValueError(f"Publisher SHA-256 mismatch for {current}")
        if current == part:
            part.replace(path)
        manifest[name] = dict(url=BASE+name,bytes=size,sha256=expected)
        if name.endswith(".zip"):
            with ZipFile(path) as z:
                assert z.testzip() is None
                entries = [m.filename for m in z.infolist() if "office" in m.filename.lower()]
            print("Office trajectory members",entries,flush=True)
        else:
            with tarfile.open(path,"r:") as tar:
                entries = {m.name:m.size for m in tar if m.isfile()}
            assert all(f"office1-{i}.7z" in entries for i in range(1,8))
            print("Office sequence archives",entries,flush=True)
        manifest[name]["members"] = entries
        tmp = root/"manifest.partial"
        tmp.write_text(json.dumps(manifest,indent=2)+"\n")
        tmp.replace(root/"manifest.json")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("data/openloris"))
    fetch(p.parse_args().root)
