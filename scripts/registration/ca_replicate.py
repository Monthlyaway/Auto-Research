"""Run one atomic result file per video and verify coverage before merging."""

import argparse
import csv
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import time

from ca_data import selected


def validate(path, expected):
    if not path.exists():
        return False
    with path.open() as f:
        rows = list(csv.DictReader(f))
    keys = [(r["pair"], r["method"]) for r in rows]
    return len(keys) == len(expected) and set(keys) == expected


def main(args):
    root = Path(args.directory)
    root.mkdir(parents=True, exist_ok=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    identity = dict(
        revision=revision,
        host=platform.node(),
        split=args.split,
        per_video=args.per_video,
    )
    manifest = root / "run.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError(f"Run specification differs from {manifest}")
    manifest.write_text(json.dumps(identity, indent=2) + "\n")
    shards = []
    for group, video, paths in selected(args.split, args.per_video):
        dest = root / f"{video}.csv"
        expected = {
            (p.stem, method) for p in paths for method in ("base", "res_mask_lk")
        }
        if not validate(dest, expected):
            print("Starting", video, len(paths), "pairs", time(), flush=True)
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("ca_inference.py")),
                    "--split",
                    args.split,
                    "--per-video",
                    str(args.per_video),
                    "--video",
                    video,
                    "--output",
                    str(dest),
                ],
                check=True,
            )
        if not validate(dest, expected):
            raise RuntimeError(f"Missing or duplicated outputs for {video}")
        shards.append(dest)
        print("Verified", video, len(expected), "rows", flush=True)
    merged = root / "all.csv"
    tmp = merged.with_suffix(".tmp.csv")
    with tmp.open("w") as f:
        for i, path in enumerate(shards):
            with path.open() as part:
                header = next(part)
                if i == 0:
                    f.write(header)
                f.writelines(part)
    tmp.replace(merged)
    print("Finished", merged, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--per-video", type=int, default=0)
    parser.add_argument("--directory", required=True)
    main(parser.parse_args())
