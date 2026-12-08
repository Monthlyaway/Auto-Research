"""Fetch the corrected Sintel depth, camera, RGB and flow training releases."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
import json
import subprocess
import shutil
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path("data/sintel")
BASE = "https://files.is.tue.mpg.de/"
ARCHIVES = {
    "images": ("sintel/MPI-Sintel-training_images.zip", 1780524916),
    "flow": ("sintel/MPI-Sintel-training_extras.zip", 3293029943),
    "geometry": ("jwulff/sintel/MPI-Sintel-depth-training-20150305.zip", 1601251750),
}


def resume(url, part, size):
    part.touch(exist_ok=True)
    # A curl retry against a whole-file output resets bytes written since that
    # invocation began. Commit each validated range independently instead.
    with TemporaryDirectory(dir=part.parent) as tmp:
        chunk, headers = [Path(tmp) / name for name in ("chunk", "headers")]
        while (start := part.stat().st_size) < size:
            end = min(start + 8 * 1024**2, size) - 1
            subprocess.run(
                [
                    "curl",
                    "-fLsS",
                    "--proxy",
                    "http://127.0.0.1:7897",
                    "--connect-timeout",
                    "25",
                    "--max-time",
                    "240",
                    "--retry",
                    "12",
                    "--retry-all-errors",
                    "--range",
                    f"{start}-{end}",
                    "-D",
                    str(headers),
                    f"{url}?range={start}-{end}",
                    "-o",
                    str(chunk),
                ],
                check=True,
            )
            ranges = re.findall(
                r"^content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)\s*$",
                headers.read_text().lower(),
                flags=re.MULTILINE,
            )
            if (
                not ranges
                or tuple(map(int, ranges[-1])) != (start, end, size)
                or chunk.stat().st_size != end - start + 1
            ):
                raise ValueError(
                    ("Incomplete or misaligned HTTP range", url, start, end)
                )
            with part.open("ab") as dst, chunk.open("rb") as src:
                shutil.copyfileobj(src, dst)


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
        resume(BASE + locator, part, size)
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
