"""Measure the two JPEG releases on four identified, geometrically checked training views."""
import csv
from hashlib import sha256
from pathlib import Path

import cv2
import h5py
import numpy as np
import requests

from slim_images import output_path
from slim_index_fetch import STORE

IMAGES = (
    (3, "0240", "5510687287_b20eedb314_o.jpg"),
    (3, "0240", "5532217663_0126ce84ff_o.jpg"),
    (4, "0559", "16409976015_4ec5c728c1_o.jpg"),
    (4, "0559", "3355457523_4511495200_o.jpg"),
)


def main():
    cv2.setNumThreads(1)
    records = []
    for part, scene, name in IMAGES:
        key = f"{scene}/images/{name}"
        member = f"MegaDepth_v1_p{part}/{scene}/dense0/imgs/{name}"
        original = STORE / "priority-inspect" / f"{part}-{name}.raw"
        if original.is_file():
            raw = original.read_bytes()
        else:
            url = f"https://api.kaggle.com/v1/datasets/download/kashiwaba/megadepth-v1-p{part}"
            response = requests.get(url, params={"filename": member, "datasetVersionNumber": 1},
                                    proxies={"https": "http://127.0.0.1:7897"}, timeout=60)
            response.raise_for_status()
            raw = response.content
        with np.load(output_path(key)) as source:
            assert "source" not in source or str(source["source"]).startswith("D2-Net")
            reference = cv2.imdecode(source["png"], cv2.IMREAD_GRAYSCALE)
            hw = tuple(source["hw"])
        full = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        depth = STORE / "depth" / scene / "dense0/depths" / Path(name).with_suffix(".h5")
        with h5py.File(depth) as h5:
            assert full.shape == hw == h5["depth"].shape
        image = cv2.resize(full, reference.shape[::-1])
        flow = cv2.calcOpticalFlowFarneback(reference, image, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        p50, p99 = np.percentile(np.linalg.norm(flow, axis=2), [50, 99])
        records.append(dict(image=key, mirror_member=member, original_sha256=sha256(raw).hexdigest(),
                            reference_gray_sha256=sha256(reference.tobytes()).hexdigest(),
                            height=full.shape[0], width=full.shape[1], opencv=cv2.__version__,
                            gray_mae=float(np.abs(reference.astype(float)-image).mean()),
                            flow_p50_px=p50, flow_p99_px=p99))
    with Path("results/stage4_slim/jpeg-control.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
