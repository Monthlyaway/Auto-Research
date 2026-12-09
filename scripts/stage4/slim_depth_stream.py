"""Stream the Cornell release to original HDF5 depth maps, without staging its 199 GiB tarball."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import tarfile
import threading
import time

import h5py
import requests

from slim_index_fetch import STORE

URL = "https://www.cs.cornell.edu/projects/megadepth/dataset/Megadepth_v1/MegaDepth_v1.tar.gz"
SIZE = 213461598257
BLOCK = 8 * 1024**2
LOCAL = threading.local()


def fetch(start):
    end = min(start + BLOCK, SIZE) - 1
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        LOCAL.session.proxies.update(https="http://127.0.0.1:7897")
    attempt = 0
    while True:
        try:
            with LOCAL.session.get(URL, params={"stage4": f"{start}-{end}", "retry": attempt % 4},
                    headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                    timeout=(20, 80), stream=True) as r:
                r.raise_for_status()
                if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                    raise ValueError("unexpected Content-Range")
                raw = r.content
                if len(raw) != end - start + 1:
                    raise ValueError("incomplete range")
                return raw
        except (requests.RequestException, ValueError) as exc:
            attempt += 1
            if attempt == 1 or attempt % 10 == 0:
                print("retry", start, attempt, type(exc).__name__, flush=True)
            time.sleep(min(45, attempt * 2))


class CornellReader(io.RawIOBase):
    def __init__(self, pool):
        self.pool = pool
        self.starts = iter(range(0, SIZE, BLOCK))
        self.pending = deque(pool.submit(fetch, next(self.starts)) for _ in range(8))
        self.current = io.BytesIO()

    def readable(self):
        return True

    def readinto(self, buf):
        count = self.current.readinto(buf)
        if count or not self.pending:
            return count
        self.current = io.BytesIO(self.pending.popleft().result())
        start = next(self.starts, None)
        if start is not None:
            self.pending.append(self.pool.submit(fetch, start))
        return self.current.readinto(buf)


def extract():
    required = set((STORE / "required-depths.txt").read_text().splitlines())
    seen = set()
    with ThreadPoolExecutor(6) as pool, tarfile.open(fileobj=io.BufferedReader(CornellReader(pool)),
                                                     mode="r|gz", bufsize=1024**2) as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".h5"):
                continue
            key = "/".join(Path(member.name).parts[-4:])
            if key not in required:
                continue
            if key in seen:
                raise ValueError(f"duplicate Cornell member {key}")
            seen.add(key)
            dest = STORE / "depth" / key
            if not dest.exists():
                data = archive.extractfile(member).read()
                with h5py.File(io.BytesIO(data), "r") as h5:
                    assert len(data) == member.size and h5["depth"].ndim == 2
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(".partial")
                tmp.write_bytes(data)
                tmp.replace(dest)
            assert dest.stat().st_size == member.size
            if len(seen) % 200 == 0:
                print("depth files", len(seen), "/", len(required), key, flush=True)
    missing = sorted(required - seen)
    if missing:
        (STORE / "missing-depths.txt").write_text("\n".join(missing) + "\n")
        raise RuntimeError(f"{len(missing)} missing Cornell depths")
    (STORE / "depth.complete").write_text(f"{len(seen)}\n")


if __name__ == "__main__":
    extract()
