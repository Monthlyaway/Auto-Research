#!/usr/bin/env bash
# Carry selected public frames over the LAN and release each staging copy after verification.
set -euo pipefail
root=outputs/rsvi-peer-frames
mkdir -p "$root"
cp data/tum-rsvi/calibration.yaml "$root/calibration.yaml"
peer=ycy/auto-research/strong-baselines-v1
ssh_args=(-F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes)
transport='ssh -F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes'
p=artifacts/modern-env/bin/python
export PYTHONPATH="$PWD/scripts/registration:$PWD/artifacts/rs-roma-pkg"
for seq in "$@"; do
    # A published cache identifies precisely the two-camera release sample.
    tag=outputs/rsvi-roma/seq$seq
    until ssh "${ssh_args[@]}" Edge-04 "cd '$peer' && .venv/bin/python -c 'import h5py,sys; f=h5py.File(\"$tag/cam1/stride20/acs.h5\"); sys.exit(0 if f.attrs.get(\"complete\",False) else 1)' 2>/dev/null"; do sleep 10; done
    rsync -a -e "$transport" "Edge-04:$peer/$tag/" "$tag/"
    list="$root/seq$seq-files.txt"
    "$p" - "$seq" "$list" <<'PY'
import h5py,json,sys
from pathlib import Path
seq=int(sys.argv[1])
prefix=f"dataset-seq{seq}/"
names={"manifest.json","publisher-md5.txt","dso/camchain.yaml","mav0/mocap0/data.csv"}
for camera in ("cam1","cam0"):
    names.add(f"mav0/{camera}/data.csv")
    for step in (10,20):
        with h5py.File(f"outputs/rsvi-roma/seq{seq}/{camera}/stride{step}/acs.h5") as f:
            assert f.attrs["complete"]
            pairs=json.loads(f.attrs["config"])["pairs"]
            for pair in pairs:
                for label in pair:
                    key,stamp=label.split("_")
                    assert key==f"seq{seq}" and stamp.isdecimal()
                    names.add(f"mav0/{camera}/data/{stamp}.png")
Path(sys.argv[2]).write_text("".join(prefix+s+"\n" for s in sorted(names)))
PY
    rsync -a --files-from="$list" -e "$transport" "Edge-04:$peer/data/tum-rsvi/" "$root/"
    (
        exec 9>outputs/5090-experiments.lock
        flock 9
        app=scripts/registration/recent/rsvi_romav2.py
        if [[ $seq == 6 ]]; then "$p" "$app" --sequence "$seq" --data "$root" --smoke; fi
        "$p" "$app" --sequence "$seq" --data "$root"
    )
    for cam in cam1 cam0; do
        for gap in 10 20; do
            file="outputs/rsvi-romav2/seq$seq/$cam/stride$gap/acs.h5"
            "$p" -c 'import h5py,sys; f=h5py.File(sys.argv[1]); assert f.attrs["complete"] and len(f["acs"])==100' "$file"
            rsync -aR -e "$transport" "$file" "Edge-04:$peer/"
            mine=$(sha256sum "$file" | cut -d' ' -f1)
            theirs=$(ssh "${ssh_args[@]}" Edge-04 "cd '$peer' && sha256sum '$file'" | cut -d' ' -f1)
            [[ $mine == "$theirs" ]]
        done
    done
    # The full publisher-verified archives remain on Edge. Remove only this
    # runner's temporary RGB copies listed in its own per-recording manifest.
    "$p" - "$root" "$list" "$seq" <<'PY'
from pathlib import Path
import sys
root=Path(sys.argv[1])
for name in Path(sys.argv[2]).read_text().splitlines():
    p=Path(name)
    if p.suffix==".png":
        assert p.parts[:2]==(f"dataset-seq{int(sys.argv[3])}","mav0") and p.parts[2] in ("cam0","cam1") and p.parts[3]=="data" and len(p.parts)==5
        (root/p).unlink(missing_ok=True)
PY
done
