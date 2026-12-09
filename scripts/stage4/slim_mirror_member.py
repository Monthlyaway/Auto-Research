"""Read one exact Cornell v1 file by its released ZIP member name and CRC."""
from functools import lru_cache
import json
from pathlib import Path
import struct
import threading
from urllib.parse import urlparse
import zlib

import requests


ROOT = Path("/data/edge/nfs/ycy/auto-research/slim-megadepth/mirror-index")
THREAD = threading.local()


@lru_cache(maxsize=4)
def catalogue(part):
    return json.loads((ROOT / f"members-{part}.json").read_text())


def member(part, key, limit):
    entry = catalogue(part).get(key)
    if entry is None:
        return None
    start, compressed, size, checksum, method = entry
    if not 0 < size <= limit or not 0 < compressed <= limit + 1024**2:
        raise ValueError(f"invalid member size for {key}")
    access = json.loads((ROOT / f"access-{part}.json").read_text())
    url = access["url"]
    if urlparse(url).hostname != "storage.googleapis.com":
        raise ValueError("unexpected mirror hostname")
    if not hasattr(THREAD, "session"):
        THREAD.session = requests.Session()
    expected_name = f"MegaDepth_v1_p{part}/{key}".encode()

    def read(offset, length):
        end = offset + length - 1
        try:
            with THREAD.session.get(url, headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"},
                                    stream=True, timeout=(10, 35)) as response:
                if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {offset}-{end}/{access['size']}":
                    raise OSError(f"mirror range response {response.status_code} for {key}")
                data = response.raw.read(length + 1)
        except requests.RequestException as exc:
            raise OSError(f"mirror transport {type(exc).__name__} for {key}") from None
        if len(data) != length:
            raise OSError(f"short transfer for {key}")
        return data

    # ZIP64 local headers normally have 20 bytes of extra fields. A larger
    # header is handled by fetching any missing tail of this same member.
    length = min(access["size"]-start, 30+len(expected_name)+128+compressed)
    raw = read(start, length)
    if raw[:4] != b"PK\x03\x04":
        raise ValueError(f"bad local header for {key}")
    name_size, extra_size = struct.unpack_from("<HH", raw, 26)
    if raw[30:30+name_size] != expected_name:
        raise ValueError(f"member name mismatch for {key}")
    at = 30 + name_size + extra_size
    payload = raw[at:at+compressed]
    if len(payload) < compressed:
        payload += read(start+at+len(payload), compressed-len(payload))
    data = zlib.decompress(payload, -15) if method == 8 else payload
    if len(data) != size or zlib.crc32(data) != checksum:
        raise ValueError(f"member integrity mismatch for {key}")
    return data
