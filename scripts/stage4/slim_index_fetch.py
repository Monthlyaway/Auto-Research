"""Fetch the authors' data.7z using independently verified byte ranges and an atomic manifest."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
import re
import time

import requests

STORE=Path("/data/edge/nfs/ycy/auto-research/slim-megadepth")
URL="https://drive.usercontent.google.com/download?id=1Oz8MT-ZvmtX4jg7baBAtDjyCfzN_GXN8&export=download&confirm=t"
SIZE=3650614060
BLOCK=8*1024**2


def fetch(start):
    end=min(start+BLOCK,SIZE)-1
    dest=STORE/"index-ranges"/str(start)
    if dest.exists() and dest.stat().st_size==end-start+1:
        return dest
    for attempt in range(30):
        try:
            with requests.get(f"{URL}&range={start}-{end}&attempt={attempt}",proxies={"https":"http://127.0.0.1:7897"},
                    headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},timeout=(20,90),stream=True) as response:
                response.raise_for_status()
                assert response.status_code==206 and response.headers.get("Content-Range")==f"bytes {start}-{end}/{SIZE}"
                tmp=dest.with_suffix(".part")
                with tmp.open("wb") as stream:
                    for chunk in response.iter_content(1024**2):
                        stream.write(chunk)
                assert tmp.stat().st_size==end-start+1
                tmp.replace(dest)
            return dest
        except (requests.RequestException,AssertionError) as err:
            print("retry",start,attempt,type(err).__name__,flush=True)
            time.sleep(min(45,attempt+1))
    raise OSError(f"Exhausted retries on range starting at {start}")


if __name__=="__main__":
    (STORE/"index-ranges").mkdir(exist_ok=True,parents=True)
    dest=STORE/"data.7z"
    if not dest.exists():
        from shutil import copyfileobj
        partial=dest.with_suffix(".partial")
        with ThreadPoolExecutor(8) as pool,partial.open("wb") as out:
            for i,path in enumerate(pool.map(fetch,range(0,SIZE,BLOCK))):
                with path.open("rb") as src:
                    copyfileobj(src,out)
                if i%32==0:
                    print("assembled",out.tell(),SIZE,flush=True)
        assert partial.stat().st_size==SIZE
        partial.replace(dest)
    with dest.open("rb") as src:
        assert src.read(6)==b"7z\xbc\xaf\x27\x1c"
        src.seek(0)
        digest=file_digest(src,"sha256").hexdigest()
    (STORE/"index-archive.json").write_text(json.dumps(dict(bytes=SIZE,sha256=digest,url=URL),indent=2)+"\n")
    print(digest,flush=True)
