"""Resume official HOT3D Aria clip archives and verify every LFS digest."""
from hashlib import file_digest
import json
from pathlib import Path
from urllib.parse import quote

from fetch_sintel import resume
from hot3d_select import BASE

if __name__ == "__main__":
    meta = json.loads(Path("results/hot3d_selection/clips.json").read_text())
    root = Path("data/hot3d-clips")
    root.mkdir(parents=True, exist_ok=True)
    for r in meta["clips"]:
        dest = root/Path(r["path"]).name
        if dest.exists():
            src = dest
        else:
            src = dest.with_suffix(".tar.part")
            resume(BASE+quote(r["path"]), src, r["size"])
        with src.open("rb") as f:
            if src.stat().st_size != r["size"] or file_digest(f,"sha256").hexdigest()!=r["sha256"]:
                raise ValueError(f"Archive checksum mismatch for {src}")
        if src != dest:
            src.replace(dest)
        print(r["sequence"], dest, "verified", flush=True)
    (root/"complete").write_text(f"{len(meta['clips'])}\n")
