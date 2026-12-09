import concurrent.futures
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import tempfile
import threading
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen
import zipfile

import cv2
import h5py
import numpy as np
from slim_mirror_member import member


COMMON = runpy.run_path(Path(__file__).with_name("stage4-edge-depth-prefetch.py"))
ROOT, PLAN, RUN = (COMMON[k] for k in ("ROOT", "PLAN", "RUN"))
DATASET = COMMON["DATASET"]
LOG = Path(__file__).with_name("stage4-edge-depth-prefetch.log")
LOG_EVENT = COMMON["log"]
LOOKAHEAD = 64 * 6
MAX_FILE = 32 * 1024 * 1024
THROTTLE = threading.Lock()
BACKOFF_UNTIL = 0.0


def part_index():
    result = {}
    if LOG.exists():
        with LOG.open() as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row["event"] == "depth ready":
                    result[row["key"].rsplit("/", 2)[0]] = int(row["part"])
    return result


def image_blob(part, key):
    try:
        return member(part, key, MAX_FILE)
    except FileNotFoundError:
        return single_file(part, key)


def single_file(part, key):
    global BACKOFF_UNTIL
    with THROTTLE:
        delay = BACKOFF_UNTIL - time.monotonic()
    if delay > 0:
        time.sleep(delay)
    url = f"{DATASET}{part}?" + urlencode(
        {"filename": f"MegaDepth_v1_p{part}/{key}", "datasetVersionNumber": 1})
    try:
        with urlopen(url, timeout=18) as response:
            data = response.read(MAX_FILE + 1)
    except HTTPError as exc:
        if exc.code == 404:
            return None
        if exc.code == 429:
            header = exc.headers.get("Retry-After", "")
            pause = int(header) if header.isdecimal() else 30
            with THROTTLE:
                BACKOFF_UNTIL = max(BACKOFF_UNTIL, time.monotonic() + pause)
        raise
    if len(data) > MAX_FILE:
        raise ValueError("Oversized individual image")
    if data.startswith(b"PK"):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            matches = [item for item in archive.infolist()
                       if Path(item.filename).name == Path(key).name]
            if len(matches) != 1 or matches[0].file_size > MAX_FILE:
                raise ValueError("Unexpected member in the image archive")
            data = archive.read(matches[0])
    return data


def load_and_prepare(item, locations):
    img_key, depth_key, camera, _ = item
    dest = (ROOT / "gray1024" / img_key).with_suffix(".npz")
    dep = ROOT / "depth" / depth_key
    if dest.is_file() or not dep.is_file():
        return
    reconstruction = depth_key.rsplit("/", 2)[0]
    source = f"{reconstruction}/imgs/{Path(img_key).name}"
    preferred = locations.get(reconstruction)
    parts = list(dict.fromkeys([preferred, 1, 2, 3, 4])) if preferred else [1, 2, 3, 4]
    for part in parts:
        if dest.is_file():
            return
        try:
            blob = image_blob(part, source)
            if blob is None:
                continue
            gray = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise ValueError("OpenCV could not decode the source image")
            h, w = gray.shape
            with h5py.File(dep, "r") as depth:
                if depth["depth"].shape != (h, w):
                    raise ValueError(f"Image {gray.shape} and depth {depth['depth'].shape} disagree")
            if abs(w - 2 * camera[0][2]) > 1 or abs(h - 2 * camera[1][2]) > 1:
                raise ValueError(f"Source dimensions {gray.shape} disagree with training intrinsics")
            scale = 1024 / max(h, w)
            resized = cv2.resize(gray, (round(w * scale), round(h * scale)))
            ok, png = cv2.imencode(".png", resized, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise ValueError("Could not encode the prepared image")
        except (OSError, ValueError, KeyError, zipfile.BadZipFile, cv2.error) as exc:
            LOG_EVENT("image unavailable", key=img_key, part=part, reason=str(exc))
            continue
        sha = hashlib.sha256(blob).hexdigest()
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix=".edge-image-", dir=dest.parent, delete=False) as stream:
            tmp = Path(stream.name)
            np.savez(stream, png=png, hw=np.array([h, w], np.int32),
                     source=f"kashiwaba/megadepth-v1-p{part}:{source}", source_sha256=sha)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(tmp, dest)
        except FileExistsError:
            pass
        else:
            LOG_EVENT("image ready", key=img_key, part=part, original_hw=[h, w], sha256=sha,
                      source="Cornell MegaDepth dense image mirrored by Kaggle")
        finally:
            tmp.unlink()
        return


def run():
    cv2.setNumThreads(1)
    meta = json.loads((PLAN / "images.json").read_text())
    validation = dict.fromkeys(map(int, np.unique(np.load(PLAN / "validation.npy"))))
    schedule = np.load(PLAN / "train.npy", mmap_mode="r", allow_pickle=False)
    moved = json.loads((PLAN / "startup-order.json").read_text())["first_batch_original_positions"]
    first_order = np.r_[moved, np.delete(np.arange(schedule.shape[1]), moved)]
    LOG_EVENT("image prefetch started", hostname=os.uname().nodename,
              lookahead_pairs=LOOKAHEAD,
              control="four 1024px reference images, optical-flow displacement p99 0.043–0.068 pixels")
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        while not (RUN / "complete").is_file():
            state = json.loads((RUN / "progress.json").read_text())
            epoch, cursor = state["epoch_index"], state["consumed_in_epoch"]
            if epoch >= len(schedule):
                return
            current = schedule[epoch][first_order] if epoch == 0 else schedule[epoch]
            image_ids = dict.fromkeys(int(i) for pair in current[cursor:cursor + LOOKAHEAD] for i in pair)
            items = [meta[i] for i in image_ids
                     if not (ROOT / "gray1024" / meta[i][0]).with_suffix(".npz").is_file()
                     and (ROOT / "depth" / meta[i][1]).is_file()]
            if not items and validation:
                for i in list(validation):
                    image, depth = meta[i][:2]
                    if (ROOT / "gray1024" / image).with_suffix(".npz").is_file():
                        del validation[i]
                    elif (ROOT / "depth" / depth).is_file():
                        items.append(meta[i])
                        if len(items) == 5:
                            break
            if items:
                locations = part_index()
                LOG_EVENT("priority window", epoch=epoch + 1, cursor=cursor, pending=len(items))
                list(pool.map(lambda item: load_and_prepare(item, locations), items))
            time.sleep(5)


if __name__ == "__main__":
    run()
