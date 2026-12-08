"""Recover the complete Bonn archive via verified byte ranges of a pinned public mirror."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
import argparse
import re
import shutil
import subprocess
from zipfile import ZipFile

from fetch_bonn import DYNAMIC

URL = "https://huggingface.co/datasets/geyongtao/bonn/resolve/383b5f8d3fbb14412a2593d2be45a09268960cea/rgbd_bonn_dataset.zip"
SIZE = 16395422367
DIGEST = "d2afdc286ecdb02a3e57cb98e3908185b1133a3f79f181970064eb177221a84b"
CHUNK = 16 * 1024**2


def get_chunk(folder, start):
    end = min(start + CHUNK, SIZE) - 1
    path = folder / f"{start:012d}.bin"
    if path.exists() and path.stat().st_size == end - start + 1:
        return
    tmp = path.with_suffix(".part")
    headers = path.with_suffix(".headers")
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
            "8",
            "--retry-all-errors",
            "--range",
            f"{start}-{end}",
            "-D",
            str(headers),
            "-o",
            str(tmp),
            f"{URL}?range={start}-{end}",
        ],
        check=True,
    )
    ranges = re.findall(
        r"^content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)\s*$",
        headers.read_text().lower(),
        re.MULTILINE,
    )
    if (
        not ranges
        or tuple(map(int, ranges[-1])) != (start, end, SIZE)
        or tmp.stat().st_size != end - start + 1
    ):
        raise ValueError((start, end, ranges))
    tmp.replace(path)
    headers.unlink()


def run(root):
    path = root / "rgbd_bonn_dataset.zip"
    if not path.exists():
        chunks = root / "mirror-parts"
        chunks.mkdir(exist_ok=True, parents=True)
        starts = list(range(0, SIZE, CHUNK))
        with ThreadPoolExecutor(6) as pool:
            for i, _ in enumerate(
                pool.map(lambda s: get_chunk(chunks, s), starts), start=1
            ):
                if i % 32 == 0:
                    print(i, len(starts), flush=True)
        tmp = path.with_suffix(".assemble")
        with tmp.open("wb") as out:
            for s in starts:
                with (chunks / f"{s:012d}.bin").open("rb") as f:
                    shutil.copyfileobj(f, out)
        with tmp.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != DIGEST:
                raise ValueError("Aggregate SHA-256 mismatch")
        tmp.replace(path)
    else:
        with path.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != DIGEST:
                raise ValueError("Existing aggregate SHA-256 mismatch")
    with ZipFile(path) as z:
        by_seq = {}
        for m in z.infolist():
            if m.is_dir():
                continue
            parts = Path(m.filename).parts
            if (
                len(parts) < 3
                or parts[0] != "rgbd_bonn_dataset"
                or ".." in parts
                or not parts[1].startswith("rgbd_bonn_")
            ):
                raise ValueError(m.filename)
            by_seq.setdefault(parts[1], {})[str(Path(*parts[1:]))] = m
        names = ["rgbd_bonn_" + s for s in ["static", "static_close_far", *DYNAMIC]]
        if set(by_seq) != set(names):
            raise ValueError("Incomplete recording list")
        # Overlapping primary archives must agree on every filename, size and CRC.
        checked = 0
        for name in names:
            original = root / (name + ".zip")
            if not original.exists():
                continue
            with ZipFile(original) as official:
                old = {
                    m.filename: (m.CRC, m.file_size)
                    for m in official.infolist()
                    if not m.is_dir()
                }
            new = {key: (m.CRC, m.file_size) for key, m in by_seq[name].items()}
            if old != new:
                raise ValueError(("Release mismatch", name))
            checked += 1
        print("Official archives matched", checked, flush=True)
        for name in names:
            ready = root / name / ".ready"
            if ready.exists():
                continue
            for rel, member in by_seq[name].items():
                dst = root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix(dst.suffix + ".tmp")
                with tmp.open("wb") as f, z.open(member) as data:
                    shutil.copyfileobj(data, f)
                tmp.replace(dst)
            for fname in ["rgb.txt", "depth.txt", "groundtruth.txt"]:
                if not (ready.parent / fname).is_file():
                    raise ValueError((name, fname))
            ready.write_text(f"{DIGEST}  rgbd_bonn_dataset.zip\n")
            print(name, len(by_seq[name]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/bonn"))
    run(p.parse_args().data)
