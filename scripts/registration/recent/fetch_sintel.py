"""Fetch the corrected Sintel depth, camera, RGB and flow training releases."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
import json
import subprocess
import shutil
import re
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
    # Preserve the existing sequential prefix and assemble verified ranges in order.
    start = part.stat().st_size
    if start >= size:
        return
    chunk_size = 8 * 1024**2
    ranges = part.with_suffix(".ranges")
    ranges.mkdir(exist_ok=True)

    def fetch(offset):
        end = min(offset + chunk_size, size) - 1
        chunk = ranges / f"{offset:012d}-{end:012d}.bin"
        if chunk.is_file() and chunk.stat().st_size == end - offset + 1:
            return chunk
        tmp = chunk.with_suffix(".part")
        headers = chunk.with_suffix(".headers")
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
                f"{offset}-{end}",
                "-D",
                str(headers),
                f"{url}?range={offset}-{end}",
                "-o",
                str(tmp),
            ],
            check=True,
        )
        status = re.findall(
            r"^content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)\s*$",
            headers.read_text().lower(),
            flags=re.MULTILINE,
        )
        if (
            not status
            or tuple(map(int, status[-1])) != (offset, end, size)
            or tmp.stat().st_size != end - offset + 1
        ):
            raise ValueError(("Misaligned range", url, offset, end))
        tmp.replace(chunk)
        headers.unlink()
        return chunk

    with ThreadPoolExecutor(6) as pool:
        for offset, chunk in zip(
            range(start, size, chunk_size),
            pool.map(fetch, range(start, size, chunk_size)),
        ):
            if part.stat().st_size != offset:
                raise ValueError(("Prefix changed", part, offset))
            with part.open("ab") as dst, chunk.open("rb") as src:
                shutil.copyfileobj(src, dst)
            chunk.unlink()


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
