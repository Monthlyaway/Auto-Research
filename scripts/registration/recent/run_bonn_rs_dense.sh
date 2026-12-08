#!/usr/bin/env bash
set -euo pipefail
stage=$1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration:$PWD/scripts/registration/recent"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
output=outputs/bonn-rs-romav2
p=.venv/bin/python
if [[ $stage == match ]]; then p=artifacts/modern-env/bin/python; fi
scenes=$("$p" -c 'from fetch_bonn import DYNAMIC; print(" ".join(["static_close_far","static",*DYNAMIC]))')
peer=ycy/auto-research/strong-baselines-v1
ssh_args=(-F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes)
transport='ssh -F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes'
for seq in $scenes; do
    path="$output/$seq"
    if [[ $stage == prepare ]]; then
        "$p" scripts/registration/recent/bonn_rs_dense.py prepare --sequence "$seq"
    elif [[ $stage == match ]]; then
        until ssh "${ssh_args[@]}" Edge-04 "test -s '$peer/$path/images.txt'"; do sleep 8; done
        mkdir -p "$path" outputs/bonn-peer-rgb
        for f in images.txt stride10/selection.json stride20/selection.json; do
            rsync -aR -e "$transport" "Edge-04:$peer/./$path/$f" ./
        done
        rsync -a --files-from="$path/images.txt" -e "$transport" "Edge-04:$peer/data/bonn/" outputs/bonn-peer-rgb/
        (
            exec 9>outputs/5090-experiments.lock
            flock 9
            app=("$p" scripts/registration/recent/bonn_rs_dense.py match --sequence "$seq" --data outputs/bonn-peer-rgb)
            if [[ $seq == static_close_far ]]; then "${app[@]}" --smoke; fi
            "${app[@]}"
        )
        for gap in 10 20; do
            d="$path/stride$gap"
            "$p" -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); n=len(json.loads((p/"selection.json").read_text())["pairs"]); assert len(list(p.glob("*.npz")))==n==int((p/"match.complete").read_text())' "$d"
            rsync -aR --exclude=match.complete -e "$transport" "$d/" "Edge-04:$peer/"
            sha256sum "$d"/*.npz > "$d/match.sha256"
            rsync -aR -e "$transport" "$d/match.sha256" "Edge-04:$peer/"
            ssh "${ssh_args[@]}" Edge-04 "cd '$peer' && sha256sum --quiet -c '$d/match.sha256'"
            rsync -aR -e "$transport" "$d/match.complete" "Edge-04:$peer/"
        done
        "$p" - "$seq" "$path/images.txt" <<'PY'
from pathlib import Path
import sys
for name in Path(sys.argv[2]).read_text().splitlines():
    p=Path(name)
    assert len(p.parts)==3 and p.parts[:2]==("rgbd_bonn_"+sys.argv[1],"rgb") and p.suffix==".png"
    (Path("outputs/bonn-peer-rgb")/p).unlink(missing_ok=True)
PY
    elif [[ $stage == solve ]]; then
        until [[ -s "$path/stride20/match.complete" ]]; do sleep 8; done
        app=("$p" scripts/registration/recent/bonn_rs_pose.py solve --sequence "$seq" --output "$output")
        if [[ $seq == static_close_far ]]; then "${app[@]}" --smoke; fi
        "${app[@]}"
    else
        exit 2
    fi
done
