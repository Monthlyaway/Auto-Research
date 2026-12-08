"""Frozen GHOF block split with exact decoded-frame exclusions."""

from hashlib import sha256
import numpy as np


def partition(hashes, benchmark):
    keys = sorted(hashes)
    # Exclude exact decoded test frames, checking both RGB/BGR conventions.
    test = np.load(benchmark, allow_pickle=True)
    test_hashes = {
        sha256(im.tobytes()).hexdigest()
        for r in test
        for k in ("img1", "img2")
        for im in (r[k], r[k][..., ::-1])
    }
    blocks = sorted(
        {i // 100 for i in keys},
        key=lambda i: sha256(f"ghof-tracks-v1/{i}".encode()).digest(),
    )[:10]
    test_overlap = [i for i in keys if hashes[i] & test_hashes]
    allowed = sorted(set(keys) - set(test_overlap))
    val = [i for i in allowed if i // 100 in blocks]
    val_images = set().union(*(hashes[i] for i in val))
    train_candidates = [i for i in allowed if i // 100 not in blocks]
    val_overlap = [i for i in train_candidates if hashes[i] & val_images]
    train = sorted(set(train_candidates) - set(val_overlap))
    return (
        train,
        val,
        dict(
            val_blocks=blocks,
            test_image_overlap=test_overlap,
            val_image_overlap=val_overlap,
        ),
    )
