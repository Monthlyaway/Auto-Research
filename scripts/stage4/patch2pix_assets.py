"""Prepare the complete released training pairs and their original undistorted image files."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import shutil
import tarfile
import threading
import time

import numpy as np
import requests

STORE = Path(os.environ.get("PATCH2PIX_STORE","/data/edge/nfs/ycy/auto-research/patch2pix-megadepth"))
RELEASE = "f4dcc2f0cbe97f97ce80d96493b9999c2dc2b82bb96ab547b285955ea34bd5ba"
ARCHIVE = "https://cvg-data.inf.ethz.ch/megadepth/Undistorted_SfM.tar.gz"
SIZE = 251040099494
BLOCK = 16*1024**2
TEST = {"0015","0022"}
# Independent real validation, full scenes; all other eligible release pairs train.
VAL = {"0001","0181"}
LOCAL = threading.local()


def atomic_json(path,obj):
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)+"\n")
    tmp.replace(path)


def inventory():
    blob=Path("data/patch2pix/release.npy").read_bytes()
    assert sha256(blob).hexdigest()==RELEASE
    pairs=np.load(io.BytesIO(blob),allow_pickle=True).item()
    refs={}
    listed=[]
    counts={}
    for scene,group in pairs.items():
        role="test_excluded" if scene in TEST else "validation" if scene in VAL else "train"
        for i,row in enumerate(group["pairs"]):
            assert all(Path(p).parts[:2]==(scene,"images") and len(Path(p).parts)==3 for p in (row.im1,row.im2))
            assert row.im1!=row.im2 and .35<=row.overlap<1
            listed.append((role,scene,i,row.im1,row.im2,float(row.overlap)))
            if scene in TEST:
                continue
            for p,crop,k in [(row.im1,row.crop1,row.K1),(row.im2,row.crop2,row.K2)]:
                info=dict(crop=list(map(float,crop)),width=2*k[0,2],height=2*k[1,2])
                assert refs.setdefault(p,info)==info
    for role in ("train","validation","test_excluded"):
        rows=[r for r in listed if r[0]==role]
        counts[role]=dict(directed=len(rows),unordered=len({tuple(sorted(r[3:5])) for r in rows}),
                          scenes=len({r[1] for r in rows}),images=len({p for r in rows for p in r[3:5]}))
        assert len({tuple(r[3:5]) for r in rows})==len(rows)
    assert len(listed)==60661
    STORE.mkdir(parents=True,exist_ok=True)
    atomic_json(STORE/"inventory.json",dict(source_sha=RELEASE,counts=counts,val=sorted(VAL),test=sorted(TEST),
                release_scenes=len(pairs),release_pairs=len(listed)))
    return refs


def fetch_block(index):
    start=index*BLOCK
    end=min(SIZE,start+BLOCK)-1
    part=STORE/"ranges"/f"{index:05d}.bin"
    if part.is_file() and part.stat().st_size==end-start+1:
        return part
    retry=0
    while True:
        try:
            if not hasattr(LOCAL,"session"):
                LOCAL.session=requests.Session()
                LOCAL.session.proxies={"https":"http://127.0.0.1:7897"}
            url=f"{ARCHIVE}?download=stage4&r={start}-{end}&v={retry%5}"
            with LOCAL.session.get(url,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},
                                   stream=True,timeout=(25,90)) as r:
                r.raise_for_status()
                assert r.status_code==206 and r.headers["content-range"]==f"bytes {start}-{end}/{SIZE}"
                tmp=part.with_suffix(".partial")
                with tmp.open("wb") as out:
                    for chunk in r.iter_content(1024**2):
                        out.write(chunk)
            assert tmp.stat().st_size==end-start+1
            tmp.replace(part)
            return part
        except (requests.RequestException,AssertionError,KeyError) as err:
            retry+=1
            if retry==1 or retry%8==0:
                print("range retry",index,retry,str(err).split(" for url:")[0],flush=True)
            time.sleep(min(45,2*retry))


def download():
    inventory()
    (STORE/"ranges").mkdir(exist_ok=True)
    total=(SIZE+BLOCK-1)//BLOCK
    with ThreadPoolExecutor(8) as pool:
        for i,_ in enumerate(pool.map(fetch_block,range(total)),1):
            if i%32==0 or i==1:
                print("download blocks",i,total,flush=True)
    (STORE/"download.complete").write_text(str(SIZE)+"\n")


class ArchiveReader(io.RawIOBase):
    """Sequential gzip stream over independently persisted, validated HTTP ranges."""
    def __init__(self):
        self.offset=0
        self.stream=None
    def readable(self):
        return True
    def readinto(self,buffer):
        if self.offset==SIZE:
            return 0
        if self.stream is None:
            path=STORE/"ranges"/f"{self.offset//BLOCK:05d}.bin"
            while not path.exists():
                time.sleep(4)
            self.stream=path.open("rb")
        n=self.stream.readinto(buffer)
        self.offset+=n
        if self.offset%BLOCK==0 or self.offset==SIZE:
            self.stream.close()
            self.stream=None
        return n


def extract():
    refs=inventory()
    root=STORE/"images"
    seen=set()
    with tarfile.open(fileobj=io.BufferedReader(ArchiveReader(),buffer_size=2**20),mode="r|gz") as tar:
        for member in tar:
            pos=Path(member.name).parts
            if not member.isfile() or len(pos)<3:
                continue
            name="/".join(pos[-3:])
            if name not in refs:
                continue
            assert name not in seen
            seen.add(name)
            output=root/name
            if not output.exists():
                output.parent.mkdir(exist_ok=True,parents=True)
                tmp=output.with_suffix(".partial")
                with tar.extractfile(member) as src,tmp.open("wb") as dst:
                    shutil.copyfileobj(src,dst)
                assert tmp.stat().st_size==member.size
                tmp.replace(output)
            assert output.stat().st_size==member.size
            if len(seen)%500==0:
                print("images",len(seen),len(refs),flush=True)
    assert seen==set(refs),sorted(set(refs)-seen)[:20]
    (STORE/"images.complete").write_text(str(len(seen))+"\n")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("inventory","download","extract"))
    a=parser.parse_args()
    {"inventory":inventory,"download":download,"extract":extract}[a.stage]()
