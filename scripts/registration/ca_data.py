"""CA-Unsupervised Coordinate-v2 protocol and public dataset preparation."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("data/ca")
GROUPS = {
    "RE": "0000011 0000016 00000147 00000155 00000158 00000107 00000239 0000030".split(),
    "LT": "0000038 0000044 0000046 0000047 00000238 00000177 00000188 00000181".split(),
    "LL": "0000085 00000100 0000091 0000092 00000216 00000226".split(),
    "SF": "00000244 00000251 0000026 0000034 00000115".split(),
    "LF": "00000104 0000031 0000035 00000129 00000141 00000200".split(),
}


def rank(name):
    return sha256(("ca-v1/" + name).encode()).digest()


def selected(split, limit):
    paths = sorted((ROOT / "Coordinate-v2").glob("*.npy"))
    if len(paths) != 4200:
        raise ValueError("Expected 4200 Coordinate-v2 records")
    by_video = defaultdict(list)
    for p in paths:
        by_video[p.name.split("_")[0]].append(p)
    for group, videos in GROUPS.items():
        ordered = sorted(videos, key=rank)
        for video in ordered[:2] if split == "dev" else ordered[2:]:
            pairs = sorted(by_video[video], key=lambda p: rank(p.name))
            yield group, video, pairs[:limit] if limit else pairs


def frames(video, names):
    dest = ROOT / "frames" / video
    dest.mkdir(parents=True, exist_ok=True)
    missing = {p for p in names if not (dest/p).is_file()}
    if missing:
        path = ROOT / "Contant-Aware-DeepH-Data" / "Data" / "Test" / f"{video}.mp4"
        cap = cv2.VideoCapture(str(path))
        num = 10000
        while missing:
            ok, frame = cap.read()
            if not ok:
                break
            num += 1
            name = f"{video}_{num}.jpg"
            if name in missing:
                tmp = dest / f"{name}.tmp.jpg"
                if not cv2.imwrite(str(tmp),frame):
                    raise IOError(tmp)
                tmp.replace(dest/name)
                missing.remove(name)
        cap.release()
        if missing:
            raise ValueError(f"Missing frames in {path}: {sorted(missing)}")
    return dest


def read(path):
    # Match reference JPEG decode and resize before grayscale conversion.
    im = cv2.imread(str(path))
    return cv2.cvtColor(cv2.resize(im,(640,360)),cv2.COLOR_BGR2GRAY)


def score(H, annotations):
    """Reproduce BasesHomo's first six, directed for subpixel v2 labels.

    Its flow field is sampled at int(p1). Applying the forward homography at
    that integer point and adding the displacement to p1 matches that operation.
    The remaining integer legacy labels use its ambiguous-direction minimum.
    """
    from common import warp
    values = []
    for p, q in annotations[:6]:
        directed = isinstance(q[0],float)
        p, q = np.asarray(p), np.asarray(q)
        ip = np.trunc(p).reshape(1,2)
        fwd = np.linalg.norm(p + warp(ip,H)[0] - ip[0] - q)
        if not directed:
            back = np.linalg.norm(warp(q.reshape(1,2), H)[0] - p)
            fwd = min(fwd,back)
        values.append(fwd)
    return float(np.mean(values))
