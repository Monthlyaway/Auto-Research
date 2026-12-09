"""Index the four version-1 Cornell ZIP bundles and refresh their temporary download URLs."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile
import time
from urllib.parse import urlparse, parse_qs
from zipfile import ZipFile

import requests

ROOT = Path("/data/edge/nfs/ycy/auto-research/slim-megadepth/mirror-index")
SIZES = (70326218662, 61054268194, 36597342315, 45636895995)


def publish(path, data):
    with NamedTemporaryFile(dir=ROOT, delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
    tmp.replace(path)


def refresh(part):
    total = SIZES[part-1]
    session = requests.Session()
    session.proxies["https"] = "http://127.0.0.1:7897"
    api = f"https://api.kaggle.com/v1/datasets/download/kashiwaba/megadepth-v1-p{part}"
    path = ROOT / f"access-{part}.json"
    now = time.time()
    if path.is_file():
        record = json.loads(path.read_text())
        if record["expires"] > now + 1200 and (ROOT / f"members-{part}.json").is_file():
            return
    footer_at = total-1024
    with session.get(api, params={"datasetVersionNumber": 1},
                     headers={"Range": f"bytes={footer_at}-{total-1}"}, allow_redirects=False,
                     stream=True, timeout=(15, 35)) as response:
        if response.status_code != 302:
            raise ValueError(f"bundle redirect status {response.status_code}")
        url = response.headers["Location"]
    parsed = urlparse(url)
    assert parsed.scheme == "https" and parsed.hostname == "storage.googleapis.com"
    args = parse_qs(parsed.query)
    issued = datetime.strptime(args["X-Goog-Date"][0], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    # Proxy clocks can differ from the node's clock. Use server-relative validity.
    def ranged(start, end):
        with session.get(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                         timeout=(15, 60), stream=True) as r:
            if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end}/{total}":
                raise ValueError(f"range mismatch for bundle {part}, status {r.status_code}")
            data = r.raw.read(end-start+2)
            assert len(data) == end-start+1
            return data

    index = ROOT / f"members-{part}.json"
    footer = ranged(footer_at, total-1)
    if not index.is_file():
        pos = footer.rindex(b"PK\x06\x06")
        size, start = struct.unpack_from("<QQ", footer, pos+40)
        assert start+size == footer_at+pos
        tail = bytearray(footer[pos:])
        struct.pack_into("<Q", tail, 48, 0)
        struct.pack_into("<Q", tail, tail.index(b"PK\x06\x07")+8, size)
        prefix = f"MegaDepth_v1_p{part}/"
        records = {}
        with ZipFile(io.BytesIO(ranged(start, start+size-1)+tail)) as archive:
            for item in archive.infolist():
                key = item.filename.removeprefix(prefix)
                if not item.filename.startswith(prefix) or Path(key).parent.name not in ("imgs", "depths") or item.is_dir():
                    continue
                assert key not in records and item.compress_type in (0, 8)
                records[key] = [item.header_offset, item.compress_size, item.file_size, item.CRC, item.compress_type]
        assert len(records) > 1000
        publish(index, json.dumps(records, separators=(",", ":")).encode())
        print("catalogued", part, len(records), flush=True)
    lifetime = int(args["X-Goog-Expires"][0])
    expires = min(issued.timestamp()+lifetime, now+lifetime)
    publish(path, json.dumps({"url": url, "expires": expires, "size": total}).encode())
    print("validated bundle", part, flush=True)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    os.chmod(ROOT, 0o700)
    def attempt(part):
        try:
            refresh(part)
        except Exception as exc:
            # Do not print signed URLs contained in Requests exceptions.
            print("catalog retry", part, type(exc).__name__, flush=True)
    with ThreadPoolExecutor(4) as pool:
        while True:
            list(pool.map(attempt, range(1, 5)))
            time.sleep(60)


if __name__ == "__main__":
    main()
