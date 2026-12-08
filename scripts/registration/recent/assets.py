"""Download pinned public camera-motion weights and test data. Resume and verify LFS."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.request import urlopen

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "grounding"))
from fetch import fetch

SNAPSHOTS = {
    "camflow": (
        "datasets",
        "Lhaippp/CamFlow-ICCV25",
        "74766094541e463a1efac029d121878922c39a91",
        (
            "basis_24.pt",
            "ckpt.pth",
            "params.json",
            "GHOF-Cam.npy",
            "comparison_methods.zip",
        ),
    ),
    "dmhomo": (
        "models",
        "Lhaippp/DMHomo",
        "0ad736b39b2698fb46ab8e9f306c0c1fd7def2ee",
        ("HEM.pth",),
    ),
}


def jobs(model):
    kind, repo, rev, files = SNAPSHOTS[model]
    with urlopen(
        f"https://huggingface.co/api/{kind}/{repo}/tree/{rev}", timeout=60
    ) as resp:
        tree = {r["path"]: r for r in json.load(resp)}
    base = "datasets/" if kind == "datasets" else ""
    return [
        (
            f"https://huggingface.co/{base}{repo}/resolve/{rev}/{name}?download=true",
            Path("data/modern") / model / name,
            tree[name],
        )
        for name in files
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", choices=list(SNAPSHOTS), nargs="+")
    args = parser.parse_args()
    work = [j for name in args.models for j in jobs(name)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, work))
