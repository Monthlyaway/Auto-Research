"""Download and validate the official MOVi-E validation or test TFRecord shards."""

import argparse
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess
from urllib.parse import urlencode

BASE = "https://storage.googleapis.com"
PREFIX = "tfds/movi_e/256x256/1.0.0"


def fetch(split, dest):
    dest.mkdir(parents=True, exist_ok=True)
    params = dict(
        prefix=f"{PREFIX}/movi_e-{split}.tfrecord",
        maxResults=1000,
        fields="nextPageToken,items(name,size,md5Hash,generation)",
    )
    items = []
    while True:
        url = BASE + "/storage/v1/b/kubric-public/o?" + urlencode(params)
        listing = json.loads(
            subprocess.check_output(["curl", "-fLsS", "--retry", "5", url])
        )
        items.extend(listing["items"])
        if "nextPageToken" not in listing:
            break
        params["pageToken"] = listing["nextPageToken"]
    if (
        len({item["name"] for item in items})
        != {"train": 1024, "validation": 64, "test": 256}[split]
    ):
        raise ValueError("Incomplete shard listing")
    if split == "train":
        items = sorted(
            items,
            key=lambda item: sha256(
                ("movi-camera-v1/" + item["name"]).encode()
            ).digest(),
        )[:32]

    def download(item):
        key = item["name"]
        path = dest / Path(key).name
        tmp = path.with_name(path.name + ".part")
        if not path.exists():
            subprocess.run(
                [
                    "curl",
                    "-fLsS",
                    "--retry",
                    "8",
                    "--retry-all-errors",
                    "-C",
                    "-",
                    BASE
                    + "/kubric-public/"
                    + key
                    + "?generation="
                    + item["generation"],
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
        check = path if path.exists() else tmp
        if check.stat().st_size != int(item["size"]):
            raise ValueError(check)
        with check.open("rb") as f:
            md5 = b64encode(file_digest(f, "md5").digest()).decode()
        if md5 != item["md5Hash"]:
            raise ValueError((path, md5))
        if check == tmp:
            tmp.replace(path)
        return path

    with ThreadPoolExecutor(3) as pool:
        for i, path in enumerate(pool.map(download, items), 1):
            print(i, len(items), path.name, flush=True)
    (dest / (split + "-manifest.json")).write_text(json.dumps(items, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["train", "validation", "test"])
    parser.add_argument("--dest", type=Path, default=Path("data/movi_e/256x256/1.0.0"))
    args = parser.parse_args()
    fetch(args.split, args.dest)
