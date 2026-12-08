"""Fetch the official per-recording archives for the Bonn RGB-D Dynamic Dataset."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
import subprocess
from zipfile import ZipFile

BASE = "https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/"
DYNAMIC = (
    "balloon balloon2 balloon_tracking balloon_tracking2 crowd crowd2 crowd3 "
    "kidnapping_box kidnapping_box2 moving_nonobstructing_box moving_nonobstructing_box2 "
    "moving_obstructing_box moving_obstructing_box2 person_tracking person_tracking2 "
    "placing_nonobstructing_box placing_nonobstructing_box2 placing_nonobstructing_box3 "
    "placing_obstructing_box removing_nonobstructing_box removing_nonobstructing_box2 "
    "removing_obstructing_box synchronous synchronous2"
).split()


def fetch(dest, seq):
    folder = dest / ("rgbd_bonn_" + seq)
    archive = folder.with_suffix(".zip")
    if (folder / ".ready").exists():
        return seq
    if not archive.exists():
        partial = archive.with_suffix(".zip.part")
        subprocess.run(
            [
                "curl",
                "-fLsS",
                "--connect-timeout",
                "25",
                "--retry",
                "7",
                "--retry-all-errors",
                "-C",
                "-",
                BASE + archive.name,
                "-o",
                str(partial),
            ],
            check=True,
        )
        partial.replace(archive)
    with ZipFile(archive) as z:
        members = [m for m in z.infolist() if m.filename.startswith(folder.name + "/")]
        names = {m.filename for m in members}
        for req in ["rgb.txt", "depth.txt", "groundtruth.txt"]:
            if str(Path(folder.name) / req) not in names:
                raise ValueError((archive, req, z.namelist()[:3]))
        for m in members:
            if ".." in Path(m.filename).parts:
                raise ValueError(m.filename)
            z.extract(m, dest)  # checks the member CRC
    with archive.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    (folder / ".ready").write_text(f"{digest}  {archive.name}\n")
    return seq


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=Path("data/bonn"))
    args = p.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        for name in pool.map(
            lambda s: fetch(args.dest, s), ["static_close_far", *DYNAMIC, "static"]
        ):
            print(name, flush=True)
