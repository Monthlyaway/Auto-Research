"""Resume the D2-Net archive using few long requests; retain each verified 16 MiB range."""
from pathlib import Path
import time

import requests

from patch2pix_assets import ARCHIVE, BLOCK, SIZE, STORE


def run():
    total=(SIZE+BLOCK-1)//BLOCK
    folder=STORE/"ranges"
    session=requests.Session()
    session.proxies.update(https="http://127.0.0.1:7897")
    i=0
    retries=0
    while i<total:
        part=folder/f"{i:05d}.bin"
        if part.is_file() and part.stat().st_size==min(BLOCK,SIZE-i*BLOCK):
            i+=1
            continue
        last=min(i+32,total)
        for j in range(i+1,last):
            if (folder/f"{j:05d}.bin").exists():
                last=j
                break
        start,end=i*BLOCK,min(SIZE,last*BLOCK)-1
        delay=0
        try:
            req=session.get(ARCHIVE,params={"run":"slim-full","bytes":f"{start}-{end}","attempt":retries},
                  headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},stream=True,timeout=(25,100))
            with req as r:
                if r.status_code==429:
                    delay=max(30,int(r.headers.get("Retry-After",30)))
                r.raise_for_status()
                if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {start}-{end}/{SIZE}":
                    raise ValueError(f"unexpected range {r.status_code} {r.headers.get('Content-Range')}")
                for index in range(i,last):
                    size=min(BLOCK,SIZE-index*BLOCK)
                    buf=bytearray()
                    while len(buf)<size:
                        piece=r.raw.read(size-len(buf))
                        if not piece:
                            raise OSError("truncated HTTP response")
                        buf.extend(piece)
                    dst=folder/f"{index:05d}.bin"
                    tmp=dst.with_suffix(".bulk-partial")
                    tmp.write_bytes(buf)
                    tmp.replace(dst)
                    if (index+1)%16==0:
                        print("original archive blocks",index+1,total,flush=True)
                i=last
                retries=0
        except Exception as err:
            retries+=1
            wait=max(delay,min(90,3*retries))
            print("resuming",i,"HTTP" if isinstance(err,requests.HTTPError) else type(err).__name__,
                  getattr(getattr(err,"response",None),"status_code",None),"delay",wait,flush=True)
            time.sleep(wait)
    (STORE/"download.complete").write_text(f"{SIZE}\n")


if __name__=="__main__":
    run()
