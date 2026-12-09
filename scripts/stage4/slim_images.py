"""Encode sampled D2-Net images using SLiM's OpenCV grayscale reader and native resize."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import os
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from patch2pix_assets import ArchiveReader, STORE as D2
from slim_index_fetch import STORE


def output_path(key):
    return (STORE / "gray1024" / key).with_suffix(".npz")


def encode(key, raw):
    dst = output_path(key)
    if dst.exists():
        return
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise ValueError(key)
    h,w = im.shape
    scale = 1024 / max(h,w)
    resized = cv2.resize(im, (round(w*scale),round(h*scale)))
    ok, png = cv2.imencode(".png", resized, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    assert ok and max(resized.shape)==1024
    dst.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dst.parent, prefix=".d2-image-", delete=False) as f:
        tmp = Path(f.name)
        np.savez(f, png=png, hw=np.array([h,w],np.int32),
                 source=f"D2-Net Undistorted_SfM/{key}", source_sha256=sha256(raw).hexdigest())
    try:
        os.link(tmp, dst)
    except FileExistsError:
        # Edge-04 may have published this view while the D2-Net JPEG was decoding.
        pass
    finally:
        tmp.unlink()


def extract():
    required = set((STORE/"required-images.txt").read_text().splitlines())
    seen = set()
    def reuse(path):
        key=path.relative_to(D2/"images").as_posix()
        if key in required:
            encode(key,path.read_bytes())
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(reuse,(p for p in (D2/"images").glob("*/images/*") if p.suffix!=".partial")))
    with tarfile.open(fileobj=io.BufferedReader(ArchiveReader(),buffer_size=1024**2),mode="r|gz",bufsize=1024**2) as archive:
        for member in archive:
            if not member.isfile():
                continue
            key="/".join(Path(member.name).parts[-3:])
            if key not in required:
                continue
            if key in seen:
                raise ValueError(f"duplicate member {key}")
            seen.add(key)
            if not output_path(key).exists():
                data=archive.extractfile(member).read()
                assert len(data)==member.size
                encode(key,data)
            if len(seen)%200==0:
                print("resized images",len(seen),"/",len(required),key,flush=True)
    if seen!=required:
        (STORE/"missing-images.txt").write_text("\n".join(sorted(required-seen))+"\n")
        raise RuntimeError(f"{len(required-seen)} missing D2-Net images")
    (STORE/"images.complete").write_text(f"{len(seen)}\n")


if __name__=="__main__":
    cv2.setNumThreads(1)
    extract()
