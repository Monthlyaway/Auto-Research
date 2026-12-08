"""Verify the observed MOVi-E split collision using the complete decoded-frame audit."""

import json
from pathlib import Path


def check_partition(train_root, eval_root, split):
    def endpoint_hashes(root, name):
        fingerprints = json.loads((root / name / "fingerprints.json").read_text())
        return {h for ends in fingerprints.values() for h in ends}

    previous = endpoint_hashes(train_root, "train")
    if split == "test":
        previous |= endpoint_hashes(train_root, "validation")
    shared = previous & endpoint_hashes(eval_root, split)
    if not shared:
        return
    audit = json.loads(Path("results/movi_split_audit.json").read_text())
    rendered = audit["shared_frames"]
    if (
        split != "test"
        or audit["shared_ordered_pairs"]
        or set(rendered) != shared
        or not all(
            rec["pixel_stats"] is not None and rec["pixel_stats"]["max"] <= 1
            for rec in rendered.values()
        )
    ):
        raise ValueError("Unaudited shared frame content")
    # Check the exact endpoints in the active feature partitions against the audit.
    for name, root in [
        ("train", train_root),
        ("validation", train_root),
        ("test", eval_root),
    ]:
        ds = json.loads((root / name / "fingerprints.json").read_text())
        if len(ds) != audit["scenes"][name]:
            raise ValueError(name)
        for h, r in rendered.items():
            expected = {
                (s, k)
                for side, s, k in r["occurrences"]
                if side == name and k in (0, 23)
            }
            actual = {
                (s, k)
                for s, ends in ds.items()
                for k, fp in zip((0, 23), ends)
                if fp == h
            }
            if actual != expected:
                raise ValueError((name, actual, expected))
