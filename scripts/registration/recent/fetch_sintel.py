"""Fetch the corrected Sintel depth, camera, RGB and flow training releases."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
import json
import subprocess
from zipfile import ZipFile


ROOT = Path("data/sintel")
BASE = "https://files.is.tue.mpg.de/"
ARCHIVES = {
    "images": ("sintel/MPI-Sintel-training_images.zip", 1780524916),
    "flow": ("sintel/MPI-Sintel-training_extras.zip", 3293029943),
    "geometry": ("jwulff/sintel/MPI-Sintel-depth-training-20150305.zip", 1601251750),
}


def unpack(name):
    locator, size = ARCHIVES[name]
    dest = ROOT / name
    ready = dest / "manifest.json"
    if ready.exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    archive = ROOT / Path(locator).name
    if not archive.exists():
        part = archive.with_suffix(".zip.part")
        subprocess.run(
            [
                "curl",
                "-fLsS",
                "--proxy",
                "http://127.0.0.1:7897",
                "--connect-timeout",
                "25",
                "--retry",
                "12",
                "--retry-all-errors",
                "-C",
                "-",
                BASE + locator,
                "-o",
                str(part),
            ],
            check=True,
        )
        if part.stat().st_size != size:
            raise ValueError((part, part.stat().st_size))
        part.replace(archive)
    if archive.stat().st_size != size:
        raise ValueError(archive)
    count = 0
    with ZipFile(archive) as z:
        for member in z.infolist():
            p = Path(member.filename)
            if p.is_absolute() or ".." in p.parts:
                raise ValueError(p)
            keep = (
                name == "geometry"
                or (name == "images" and ("clean" in p.parts or "final" in p.parts))
                or (
                    name == "flow"
                    and any(
                        tag in p.parts
                        for tag in ("flow", "invalid", "occlusions", "sdk")
                    )
                )
            )
            if keep and not member.is_dir():
                z.extract(member, dest)
                count += 1
    if count < 1000:
        raise ValueError((name, count))
    with archive.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    tmp = ready.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            dict(url=BASE + locator, size=size, sha256=digest, files=count), indent=2
        )
        + "\n"
    )
    tmp.replace(ready)
    print(name, count, digest, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(unpack, ARCHIVES))
