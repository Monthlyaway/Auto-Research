"""Fetch the pinned indoor metric depth releases and check their LFS digests."""

import argparse
from hashlib import file_digest
from pathlib import Path
import subprocess
import requests

REVISIONS = {
    "small": "8078d68a9c75a972131914f6afd0c1723be0da7f",
    "large": "d2fc6a93601aabb1139a3bf0ebfcb4e89c67817f",
}


def run(size):
    repo = f"depth-anything/Depth-Anything-V2-Metric-Indoor-{size.title()}-hf"
    rev = REVISIONS[size]
    proxy = "http://127.0.0.1:7897"
    tree = requests.get(
        f"https://huggingface.co/api/models/{repo}/tree/{rev}",
        proxies={"https": proxy},
        timeout=45,
    )
    tree.raise_for_status()
    folder = Path(f"checkpoints/depth-anything-v2-indoor-{size}")
    folder.mkdir(parents=True, exist_ok=True)
    files = {f["path"]: f for f in tree.json()}
    for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
        f = files[name]
        out = folder / name
        tmp = out.with_suffix(".part")
        if not out.exists():
            subprocess.run(
                [
                    "curl",
                    "-fLsS",
                    "--proxy",
                    proxy,
                    "--retry",
                    "10",
                    "--retry-all-errors",
                    "--connect-timeout",
                    "30",
                    "-C",
                    "-",
                    "-o",
                    str(tmp),
                    f"https://huggingface.co/{repo}/resolve/{rev}/{name}",
                ],
                check=True,
            )
        current = out if out.exists() else tmp
        with current.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if current.stat().st_size != f["size"] or (
            "lfs" in f and digest != f["lfs"]["oid"]
        ):
            raise ValueError((name, digest))
        if current == tmp:
            tmp.replace(out)
        print(size, name, out.stat().st_size, digest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("size", choices=REVISIONS)
    run(p.parse_args().size)
