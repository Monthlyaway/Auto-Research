"""Select one central clip in each official HOT3D Aria test recording using identities only."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

REV = "30fe9674782f32e1e5edba98476b6ff4300132c5"
BASE = "https://huggingface.co/datasets/bop-benchmark/hot3d/resolve/"+REV+"/"


def run(source, output):
    def load(name):
        return json.loads((source/("hot3d-"+name)).read_text())
    definitions, catalog, splits = load("def"), load("catalog"), load("split")
    groups = {}
    available = {int(Path(r["path"]).stem.split("-")[1]):r for r in catalog}
    assert set(available) == set(splits["test_bop"]["Aria"])
    for i in sorted(available):
        desc = definitions[str(i)]
        assert desc["device"].lower()=="aria" and len(desc["per_frame_timestamps_ns"])==150
        t = desc["per_frame_timestamps_ns"][0]["214-1"]
        groups.setdefault(desc["sequence_id"], []).append((t,i))
    recordings = []
    for seq, options in sorted(groups.items()):
        _, i = sorted(options)[(len(options)-1)//2]
        meta = available[i]
        stamps = definitions[str(i)]["per_frame_timestamps_ns"]
        recordings.append(dict(sequence=seq,participant=seq.split("_")[0],clip=i,path=meta["path"],
                               size=meta["size"],sha256=meta["lfs"]["oid"],options=len(options),
                               first_timestamp_ns=stamps[0]["214-1"],last_timestamp_ns=stamps[-1]["214-1"]))
    assert len(recordings)==54 and len({s["participant"] for s in recordings})==5
    hashes = {}
    for k in ("def","catalog","split"):
        with (source/("hot3d-"+k)).open("rb") as f:
            hashes[k] = file_digest(f,"sha256").hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(revision=REV,metadata_hashes=hashes,clips=recordings),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=Path("artifacts/papers"))
    p.add_argument("--output",type=Path,default=Path("results/hot3d_selection/clips.json"))
    a=p.parse_args()
    run(a.source,a.output)
