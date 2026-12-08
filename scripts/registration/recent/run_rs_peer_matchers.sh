#!/usr/bin/env bash
set -euo pipefail
peer=ycy/auto-research/strong-baselines-v1
transport='ssh -F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes'
ssh_args=(-F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes)
p=artifacts/modern-env/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
stage=outputs/rsvi-peer-mainframes
mkdir -p "$stage"
cp data/tum-rsvi/calibration.yaml "$stage/"
for seq in "$@"; do
    folder=dataset-seq$seq
    manifest="$stage/$folder.sources"
    for f in manifest.json publisher-md5.txt dso/camchain.yaml mav0/cam0/data.csv mav0/cam1/data.csv mav0/mocap0/data.csv; do
        echo "$folder/$f"
    done > "$manifest"
    rsync -a -e "$transport" --files-from="$manifest" "Edge-04:$peer/data/tum-rsvi/" "$stage/"
    images="$stage/$folder.images"
    "$p" scripts/registration/recent/rsvi_stage_ids.py --data "$stage" --sequence "$seq" --output "$images"
    rsync -a -e "$transport" --files-from="$images" "Edge-04:$peer/data/tum-rsvi/" "$stage/"
    (
        exec 9>outputs/5090-experiments.lock
        flock 9
        apps=(rsvi_roma rsvi_romav2 rsvi_affine_pose)
        caches=(rsvi-roma rsvi-romav2 rsvi-branch)
        for i in 0 1 2; do
            app=("$p" "scripts/registration/recent/${apps[i]}.py" --data "$stage")
            if [[ $i == 0 ]]; then app+=(--sequences "$seq"); else app+=(--sequence "$seq"); fi
            if [[ $seq == 8 ]]; then "${app[@]}" --smoke; fi
            "${app[@]}"
            for cam in cam0 cam1; do
                for gap in 10 20; do
                    f="outputs/${caches[i]}/seq$seq/$cam/stride$gap/acs.h5"
                    "$p" -c 'import h5py,sys; h=h5py.File(sys.argv[1]); assert h.attrs["complete"] and len(h["acs"])==100' "$f"
                    rsync -aR -e "$transport" "$f" "Edge-04:$peer/"
                    mine=$(sha256sum "$f" | cut -d' ' -f1)
                    theirs=$(ssh "${ssh_args[@]}" Edge-04 "cd '$peer' && sha256sum '$f'" | cut -d' ' -f1)
                    [[ $mine == "$theirs" ]]
                done
            done
        done
    )
    "$p" - "$stage" "$images" "$folder" <<'PY'
from pathlib import Path
import sys
for line in Path(sys.argv[2]).read_text().splitlines():
    p=Path(line)
    assert len(p.parts)==5 and p.parts[:2]==(sys.argv[3],"mav0") and p.parts[2] in ("cam0","cam1") and p.parts[3]=="data" and p.suffix==".png"
    (Path(sys.argv[1])/p).unlink(missing_ok=True)
PY
done
