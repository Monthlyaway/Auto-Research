"""Fetch immutable model and data snapshots. Verify each LFS object by digest."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen

HUB = "https://huggingface.co"
MODEL = "Qwen/Qwen3-VL-8B-Instruct"
MODEL_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
DATASET = "lirang04/GroundingME"
EVAL_REV = "6867f7a045596d29cd77a14a01d22d4a68d64fb6"
EVAL_SHA = "3573679f48ed078f3f959fcaa267f7ca40dccb00ce060865e7ddfe2d4d54b24d"
EVALUATOR = Path("artifacts/upstream/groundingme_eval.py")
DATA_REV = "78e3c7974b2b1db0ea52266969e40f664a38e330"


def snapshot(kind, name, revision, subtree, dest):
    endpoint = f"{HUB}/api/{kind}/{name}/tree/{revision}{subtree}"
    with urlopen(endpoint, timeout=60) as f:
        entries = json.load(f)
    root = "" if kind == "models" else "datasets/"
    jobs = []
    for entry in entries:
        file = entry["path"]
        if entry["type"] != "file" or file in ["README.md", ".gitattributes"]:
            continue
        url = f"{HUB}/{root}{name}/resolve/{revision}/{file}?download=true"
        jobs.append((url, dest / Path(file).name, entry))
    return jobs


def fetch(job):
    url, path, entry = job
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    if not path.exists():
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--retry",
                "4",
                "--retry-all-errors",
                "--continue-at",
                "-",
                "--output",
                str(tmp),
                url,
            ],
            check=True,
        )
        if tmp.stat().st_size != entry["size"]:
            raise ValueError(f"Truncated {path.name}")
        tmp.replace(path)
    if path.stat().st_size != entry["size"]:
        raise ValueError(f"Unexpected size {path.name}")
    if "lfs" in entry:
        digest = sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(4 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != entry["lfs"]["oid"]:
            raise ValueError(f"Checksum mismatch {path.name}")
    print(path, flush=True)


def fetch_evaluator():
    if not EVALUATOR.exists():
        EVALUATOR.parent.mkdir(parents=True, exist_ok=True)
        path = EVALUATOR.with_suffix(".py.part")
        url = f"https://raw.githubusercontent.com/lirang04/GroundingME/{EVAL_REV}/evaluate.py"
        subprocess.run(
            ["curl", "-fLsS", "--retry", "4", url, "-o", str(path)], check=True
        )
        if sha256(path.read_bytes()).hexdigest() != EVAL_SHA:
            raise ValueError("GroundingME evaluator checksum mismatch")
        path.replace(EVALUATOR)
    if sha256(EVALUATOR.read_bytes()).hexdigest() != EVAL_SHA:
        raise ValueError("Unexpected evaluator on disk")


if __name__ == "__main__":
    fetch_evaluator()
    dataset = snapshot("datasets", DATASET, DATA_REV, "/data", Path("data/groundingme"))
    model = snapshot("models", MODEL, MODEL_REV, "", Path("checkpoints/qwen3-vl-8b"))
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, dataset + model))
