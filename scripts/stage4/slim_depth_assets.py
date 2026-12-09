"""Retrieve original MegaDepth HDF5 depth maps from public ZIP64 mirrors by member and CRC."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import struct
import time
from zipfile import ZipFile
import zlib

import requests

from slim_index_fetch import STORE

SIZES=(70326218662,61054268194,36597342315,45636895995)


def ranged(part,start,end):
    url=f"https://www.kaggle.com/api/v1/datasets/download/kashiwaba/megadepth-v1-p{part}"
    expected=f"bytes {start}-{end}/{SIZES[part-1]}"
    for attempt in range(12):
        try:
            with requests.get(url,params={"stage4_range":f"{start}-{end}","try":attempt%3} if attempt else {},
                     proxies={"https":"http://127.0.0.1:7897"},headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},
                     stream=True,timeout=(20,100)) as r:
                r.raise_for_status()
                assert r.status_code==206 and r.headers.get("Content-Range")==expected
                data=r.content
                assert len(data)==end-start+1
                return data
        except (AssertionError,requests.RequestException) as ex:
            if attempt==11:
                raise RuntimeError(f"failed part {part} range {start}-{end}") from ex
            time.sleep(min(25,attempt+1))


def catalog(part):
    folder=STORE/"depth-catalog"
    dst=folder/f"p{part}.json"
    if dst.exists():
        return
    total=SIZES[part-1]
    footer=ranged(part,total-1024,total-1)
    marker=footer.rindex(b"PK\x06\x06")
    cdsize,offset=struct.unpack_from("<QQ",footer,marker+40)
    assert offset+cdsize==total-1024+marker
    cdir=ranged(part,offset,offset+cdsize-1)
    # Rebase the archive directory to byte zero to read the central metadata
    # with Python's standard ZIP parser; member offsets still reference the original file.
    tail=bytearray(footer[marker:])
    struct.pack_into("<Q",tail,48,0)
    locator=tail.index(b"PK\x06\x07")
    struct.pack_into("<Q",tail,locator+8,cdsize)
    records={}
    with ZipFile(io.BytesIO(cdir+tail)) as arc:
        for e in arc.infolist():
            p=Path(e.filename)
            if p.suffix!=".h5" or p.parent.name!="depths":
                continue
            rel="/".join(p.parts[-4:])
            assert rel not in records and e.compress_type in (0,8)
            records[rel]=[part,e.header_offset,e.compress_size,e.file_size,e.CRC,e.compress_type,len(e.filename.encode())]
    assert len(records)>1000
    folder.mkdir(exist_ok=True)
    tmp=dst.with_suffix(".partial")
    tmp.write_text(json.dumps(records,separators=(",",":")))
    tmp.replace(dst)
    print("depth catalog",part,len(records),flush=True)


def materialize(item):
    rel,(part,offset,compressed,size,crc,method,nlen)=item
    dst=STORE/"depth"/rel
    if dst.exists():
        assert dst.stat().st_size==size
        return
    # Read local name and extra fields plus payload in one range; assert the
    # member identity and uncompressed CRC before publishing a depth file.
    pad=256
    raw=ranged(part,offset,min(offset+30+nlen+pad+compressed-1,SIZES[part-1]-1))
    assert raw[:4]==b"PK\x03\x04"
    n,x=struct.unpack_from("<HH",raw,26)
    assert raw[30:30+n].decode().endswith("/"+rel)
    lo=30+n+x
    payload=raw[lo:lo+compressed]
    if len(payload)!=compressed:
        payload=ranged(part,offset+lo,offset+lo+compressed-1)
    data=zlib.decompress(payload,-15) if method==8 else payload
    assert len(data)==size and zlib.crc32(data)==crc and data.startswith(b"\x89HDF")
    dst.parent.mkdir(exist_ok=True,parents=True)
    tmp=dst.with_suffix(".partial")
    tmp.write_bytes(data)
    tmp.replace(dst)


def run():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("catalog","fetch"))
    args=parser.parse_args()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(catalog,range(1,5)))
    if args.mode=="catalog":
        return
    all_depths={}
    for part in range(1,5):
        d=json.loads((STORE/"depth-catalog"/f"p{part}.json").read_text())
        assert not all_depths.keys()&d.keys()
        all_depths.update(d)
    keys=[s.strip() for s in (STORE/"required-depths.txt").read_text().splitlines()]
    assert len(set(keys))==len(keys) and all(k in all_depths for k in keys)
    with ThreadPoolExecutor(8) as pool:
        for i,_ in enumerate(pool.map(materialize,((k,all_depths[k]) for k in keys)),1):
            if i%200==0:
                print("original depths",i,len(keys),flush=True)
    (STORE/"depth.complete").write_text(str(len(keys))+"\n")


if __name__=="__main__":
    run()
