"""Compare the released timestamp indices, ZIP members and on-disk Bonn inputs."""

import argparse
import csv
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from fetch_bonn import DYNAMIC
from tum import records


def inventory(root):
    with ZipFile(root / "rgbd_bonn_dataset.zip") as archive:
        members = set(archive.namelist())
    for seq in ["static_close_far", "static", *DYNAMIC]:
        folder = root / ("rgbd_bonn_" + seq)
        for sensor in ("rgb", "depth"):
            listed = set(np.loadtxt(folder / (sensor + ".txt"), dtype=str)[:, 1])
            actual = {str(p.relative_to(folder)) for p in (folder / sensor).glob("*.png")}
            part = f"rgbd_bonn_dataset/{folder.name}/{sensor}/"
            released = {f"{sensor}/{n[len(part):]}" for n in members if n.startswith(part) and n.endswith(".png")}
            if actual != released or actual - listed:
                raise ValueError((seq, sensor))
            if sensor == "depth":
                ts, _, zs, _, pose, dep = records(folder)
                gaps = np.arange(0, len(ts)-3, 4)
                ids = gaps[pose[gaps] & pose[gaps+3] & dep[gaps]]
                source_missing = sum(zs[i] not in actual for i in ids)
                target_missing = sum(zs[i] in actual and dep[i+3] and zs[i+3] not in actual for i in ids)
            else:
                source_missing = target_missing = ""
            yield dict(sequence=seq, sensor=sensor, indexed=len(listed), archived=len(released),
                       missing=len(listed-actual), gap3_associated_source_missing=source_missing,
                       gap3_associated_target_missing=target_missing)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data/bonn"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    data = list(inventory(a.root))
    with a.output.open("w") as f:
        w = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
        w.writeheader()
        w.writerows(data)
