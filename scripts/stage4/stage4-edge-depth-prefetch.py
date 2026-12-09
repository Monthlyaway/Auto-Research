import concurrent.futures
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen
import zipfile

import h5py
import numpy as np
from slim_mirror_member import member


ROOT = Path("/data/edge/nfs/ycy/auto-research/slim-megadepth")
PLAN = ROOT / "plan"
RUN = ROOT / "refiner-affineloma-seed66"
DATASET = "https://api.kaggle.com/v1/datasets/download/kashiwaba/megadepth-v1-p"
DEPTH_LIMIT = 64 * 1024 * 1024
LOOKAHEAD = 64 * 6
SCENE_PARTS = {"0036": 1, "0240": 3, "0559": 4}
PART_LOCK = threading.Lock()
BACKOFF_UNTIL = 0.0


def log(event, **fields):
    print(json.dumps({"time": datetime.datetime.now().astimezone().isoformat(),
                      "event": event, **fields}), flush=True)


def validation_lookahead(train, pending, workers, ready, eligible):
    """Use the existing workers for one validation view per eight missing train views."""
    limit = (len(train) + 7) // 8 if train else workers
    val = []
    for key in list(pending):
        if ready(key):
            del pending[key]
        elif eligible(key):
            val.append(key)
            if len(val) == limit:
                break
    ordered = []
    for i in range(0, len(train), 8):
        ordered.extend(train[i:i + 8])
        ordered.extend(val[i // 8:i // 8 + 1])
    return ordered if train else val, len(val)


def mirror(part, key):
    try:
        return member(part, key, DEPTH_LIMIT)
    except FileNotFoundError:
        return single_file(part, key)


def single_file(part, key):
    global BACKOFF_UNTIL
    name = f"MegaDepth_v1_p{part}/{key}"
    url = f"{DATASET}{part}?" + urlencode({"filename": name, "datasetVersionNumber": 1})
    with PART_LOCK:
        delay = BACKOFF_UNTIL - time.monotonic()
    if delay > 0:
        time.sleep(delay)
    try:
        with urlopen(url, timeout=18) as response:
            blob = response.read(DEPTH_LIMIT + 1)
    except HTTPError as error:
        if error.code == 404:
            return None
        if error.code == 429:
            retry = error.headers.get("Retry-After", "")
            delay = int(retry) if retry.isdecimal() else 30
            with PART_LOCK:
                BACKOFF_UNTIL = max(BACKOFF_UNTIL, time.monotonic() + delay)
        raise
    if len(blob) > DEPTH_LIMIT:
        raise ValueError("Oversized single-file response")
    if blob.startswith(b"PK"):
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            matches = [member for member in archive.infolist()
                       if Path(member.filename).name == Path(key).name]
            if len(matches) != 1 or matches[0].file_size > DEPTH_LIMIT:
                raise ValueError("Unexpected member in the depth archive")
            blob = archive.read(matches[0])
    with h5py.File(io.BytesIO(blob), "r") as h5:
        depth = h5["depth"]
        if depth.ndim != 2 or min(depth.shape) <= 0 or max(depth.shape) > 2000:
            raise ValueError(f"Unexpected depth shape {depth.shape}")
    return blob


def fetch(key):
    target = ROOT / "depth" / key
    if target.is_file():
        return
    scene = key.split("/", 1)[0]
    with PART_LOCK:
        preferred = SCENE_PARTS.get(scene)
    parts = list(dict.fromkeys([preferred, 1, 2, 3, 4])) if preferred else [1, 2, 3, 4]
    for part in parts:
        try:
            blob = mirror(part, key)
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
            log("depth retry", key=key, part=part, reason=f"{type(error).__name__}: {error}")
            continue
        if blob is None:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix=".edge-depth-", dir=target.parent, delete=False) as handle:
            tmp = Path(handle.name)
            handle.write(blob)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp, target)
        except FileExistsError:
            pass
        else:
            log("depth ready", key=key, part=part, bytes=len(blob),
                sha256=hashlib.sha256(blob).hexdigest())
        finally:
            tmp.unlink()
        with PART_LOCK:
            SCENE_PARTS[scene] = part
        return


def run():
    control = "0559/dense0/depths/3355457523_4511495200_o.h5"
    if mirror(4, control) != (ROOT / "depth" / control).read_bytes():
        raise RuntimeError("The original-depth mirror failed its byte-for-byte check")
    meta = json.loads((PLAN / "images.json").read_text())
    validation = dict.fromkeys(meta[i][1] for i in np.unique(np.load(PLAN / "validation.npy")))
    schedule = np.load(PLAN / "train.npy", mmap_mode="r", allow_pickle=False)
    moved = json.loads((PLAN / "startup-order.json").read_text())["first_batch_original_positions"]
    first_order = np.r_[moved, np.delete(np.arange(schedule.shape[1]), moved)]
    log("depth prefetch started", hostname=os.uname().nodename, workers=6,
        lookahead_pairs=LOOKAHEAD, checksum_control=control)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        while not (RUN / "complete").is_file():
            state = json.loads((RUN / "progress.json").read_text())
            epoch, cursor = state["epoch_index"], state["consumed_in_epoch"]
            if epoch >= len(schedule):
                return
            current = schedule[epoch][first_order] if epoch == 0 else schedule[epoch]
            keys = dict.fromkeys(meta[int(i)][1] for row in current[cursor:cursor + LOOKAHEAD] for i in row)
            missing = [key for key in keys if not (ROOT / "depth" / key).is_file()]
            missing, nval = validation_lookahead(missing, validation, 6,
                lambda key: (ROOT / "depth" / key).is_file(), lambda key: True)
            if missing:
                log("priority window", epoch=epoch + 1, cursor=cursor, missing=len(missing), validation=nval)
                list(executor.map(fetch, missing))
            time.sleep(8 if not missing else 2)


if __name__ == "__main__":
    run()
