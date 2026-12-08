"""Resume official EuRoC-format TUM rolling-shutter recordings and verify their images."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import tarfile

import cv2

from fetch_sintel import resume

# Byte ranges and publisher's <archive>.md5 files from the EuRoC export.
ARCHIVES = {
    1: (1847756800, "cd7a07d1ab7c412a4ee4d5fbe303efd4"),
    2: (1214996480, "d2c581db1323d47065d9f4dd638cdc51"),
    3: (2245027840, "f5f3f7be5ac178e9ec73f0a4eb27be19"),
    4: (1719214080, "87ced764087f9fc9d62f1ae305c87d83"),
    5: (3829821440, "67b4b0854ef7a5dceabbb68b4458760d"),
    6: (1958287360, "8c18f49c4835ca47ec6f44733853af80"),
    7: (1753026560, "ac21e1f661c9dbc896574dbf9f38d419"),
    8: (2373068800, "504b7cf9b4d28e51fa162b2f54d39e33"),
    9: (2014433280, "aa105ece206a3f062bdf9c3ccf16e7c2"),
    10: (2446622720, "65f2d82d985bff1f08b5c368ba3c0661"),
}
BASE = "https://cdn3.vision.in.tum.de/rolling/exported/euroc/"


def fetch(root, seq):
    name = f"dataset-seq{seq}"
    root.mkdir(exist_ok=True, parents=True)
    dest = root / name
    ready = dest / "manifest.json"
    size, expected_md5 = ARCHIVES[seq]
    receipt = dest / "publisher-md5.txt"
    if ready.is_file() and receipt.is_file() and receipt.read_text().split()[0] == expected_md5:
        return
    archive = root / (name + ".tar")
    url = BASE + archive.name
    if not archive.exists():
        part = archive.with_suffix(".tar.part")
        resume(url, part, size)
        if part.stat().st_size != size:
            raise ValueError(part)
        part.replace(archive)
    if archive.stat().st_size != size:
        raise ValueError(archive)
    with archive.open("rb") as stream:
        if file_digest(stream, "md5").hexdigest() != expected_md5:
            raise ValueError(("Publisher MD5 mismatch", archive))
    if ready.is_file():
        receipt.write_text(f"{expected_md5}  {archive.name}\n")
        return
    with archive.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    images = {}
    entries = set()
    with tarfile.open(archive, "r:") as tar:
        for m in tar:
            item = Path(m.name)
            if item.is_absolute() or ".." in item.parts or item.parts[0] != name:
                raise ValueError(m.name)
            # The DSO camera image directories are aliases to the EuRoC streams.
            if m.issym() and tuple(item.parts[1:]) in {("dso", "cam0", "images"), ("dso", "cam1", "images")}:
                if m.linkname != f"../../mav0/{item.parts[2]}/data":
                    raise ValueError(m.linkname)
                continue
            if m.isdir():
                continue
            if not m.isfile() or m.name in entries:
                raise ValueError(m.name)
            entries.add(m.name)
            path = root / item
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".partial")
            with tar.extractfile(m) as source, tmp.open("wb") as out:
                shutil.copyfileobj(source, out)
            if tmp.stat().st_size != m.size:
                raise ValueError(m.name)
            if path.suffix.lower() in (".jpg", ".png"):
                image = cv2.imread(str(tmp), cv2.IMREAD_UNCHANGED)
                if image is None or image.shape[:2] != (1024,1280):
                    raise ValueError(m.name)
                group = str(item.parent.relative_to(name))
                images[group] = images.get(group, 0) + 1
            tmp.replace(path)
    if any(images.get(f"mav0/{cam}/data", 0) < 100 for cam in ("cam0", "cam1")):
        raise ValueError(images)
    tmp = ready.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(url=url, size=size, sha256=digest,
                                   members=len(entries), images=images), indent=2) + "\n")
    tmp.replace(ready)
    receipt.write_text(f"{expected_md5}  {archive.name}\n")
    print(name, images, digest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sequences", nargs="+", type=int, choices=ARCHIVES, default=[1,2])
    p.add_argument("--root", type=Path, default=Path("data/tum-rsvi"))
    a = p.parse_args()
    for seq in a.sequences:
        fetch(a.root, seq)
