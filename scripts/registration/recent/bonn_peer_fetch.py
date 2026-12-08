"""Seed missing static-recording ranges of the pinned Bonn archive on Edge-04."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess

from fetch_bonn_mirror import CHUNK, get_chunk

REMOTE = "ycy/auto-research/strong-baselines-v1/data/bonn/mirror-parts"
CONFIG = "/home/agiuser/.ssh/ssh-peer-edge-04.conf"
SSH = ["ssh", "-F", CONFIG, "-o", "BatchMode=yes", "Edge-04"]
LOCAL = Path("outputs/bonn-peer-chunks")


def seed(part):
    start = part * CHUNK
    name = f"{start:012d}.bin"
    # The Edge downloader advances in ascending order. Work from the end of
    # the static video, skipping both its finalized and in-flight ranges.
    cmd = f"cd {REMOTE} && test ! -e {name} && test ! -e {start:012d}.headers"
    status = subprocess.run([*SSH, cmd]).returncode
    if status == 1:
        return
    if status != 0:
        raise RuntimeError(("remote availability", status, start))
    if shutil.disk_usage(LOCAL).free < 2 * 1024**3:
        raise OSError("Less than 2 GiB free")
    get_chunk(LOCAL, start)
    subprocess.run(
        [
            "rsync",
            "-a",
            "--ignore-existing",
            "-e",
            f"ssh -F {CONFIG} -o BatchMode=yes",
            str(LOCAL / name),
            f"Edge-04:{REMOTE}/",
        ],
        check=True,
    )
    print("seeded", start, name, flush=True)


if __name__ == "__main__":
    LOCAL.mkdir(parents=True, exist_ok=True)
    # Central-directory offsets of the static RGB/depth members are 1356–6864 MiB.
    with ThreadPoolExecutor(8) as pool:
        for _ in pool.map(seed, range(429, 83, -1)):
            pass
