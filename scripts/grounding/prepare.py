"""Group related benchmark images before splitting or probing model failures."""

import csv
from functools import lru_cache
from hashlib import sha256
import io
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

DATA = Path("data/groundingme")
MANIFEST = Path("results/groundingme_split.csv")


def rows():
    for path in sorted(DATA.glob("test-*.parquet")):
        parquet = pq.ParquetFile(path)
        for group in range(parquet.num_row_groups):
            table = parquet.read_row_group(group)
            for idx in range(len(table)):
                yield path, group, idx, table.slice(idx, 1).to_pylist()[0]


def prepare():
    entries = []
    for path, group, idx, sample in rows():
        raw = sample["image"]["bytes"]
        im = Image.open(io.BytesIO(raw))
        thumb = np.asarray(
            im.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32
        )
        dct = cv2.dct(thumb)[:8, :8].reshape(-1)[1:]
        phash = int.from_bytes(np.packbits(dct > np.median(dct)).tobytes(), "big")
        entries.append(
            dict(
                id=sample["id"],
                shard=path.name,
                row_group=group,
                row=idx,
                category=sample["subtask_l1"],
                w=im.width,
                h=im.height,
                sha=sha256(raw).hexdigest(),
                phash=phash,
            )
        )
    if len(entries) != 1005 or len({r["id"] for r in entries}) != 1005:
        raise ValueError("Expected all 1,005 unique examples")
    parent = list(range(len(entries)))

    def root(idx):
        while parent[idx] != idx:
            idx = parent[idx]
        return idx

    for i, a in enumerate(entries):
        for j in range(i):
            b = entries[j]
            similar_aspect = abs(np.log(a["w"] * b["h"] / (b["w"] * a["h"]))) < 0.03
            if a["sha"] == b["sha"] or (
                similar_aspect and (a["phash"] ^ b["phash"]).bit_count() <= 5
            ):
                parent[root(i)] = root(j)
    group_key = {}
    for i, r in enumerate(entries):
        group_key[root(i)] = min(r["sha"], group_key.get(root(i), r["sha"]))
    for i, r in enumerate(entries):
        r["image_group"] = group_key[root(i)]
        rank = (
            int(sha256(("gme-v1/" + r["image_group"]).encode()).hexdigest()[:16], 16)
            / 2**64
        )
        r["split"] = "dev" if rank < 0.25 else "test"
        del r["phash"]
    with MANIFEST.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=entries[0].keys())
        writer.writeheader()
        writer.writerows(entries)
    print("Image groups", len(group_key), "rows", len(entries))


@lru_cache(maxsize=1)
def row_group(shard, group):
    return pq.ParquetFile(DATA / shard).read_row_group(group)


def example(record):
    table = row_group(record["shard"], int(record["row_group"]))
    record_data = table.slice(int(record["row"]), 1).to_pylist()[0]
    if str(record_data["id"]) != record["id"]:
        raise ValueError("Manifest row mismatch")
    return record_data


if __name__ == "__main__":
    prepare()
