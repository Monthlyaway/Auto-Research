#!/usr/bin/env bash
set -euo pipefail
p=.venv/bin/python
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/artifacts/movi-geometry-deps:$PWD/scripts/registration${PYTHONPATH:+:$PYTHONPATH}"
app=scripts/registration/recent/bonn_adapt.py
mapfile -t all < <("$p" -c 'import sys; sys.path.insert(0,"scripts/registration/recent"); from fetch_bonn import DYNAMIC; print(*DYNAMIC, sep="\n")')
[[ ${#all[@]} == 24 ]]
while [[ ! -s outputs/tum-adapt-full/complete.json || ! -s outputs/bonn-disparity-full/${all[0]}.csv ]]; do sleep 10; done
exec 9>outputs/edge-experiments.lock
flock 9
"$p" "$app" --smoke --sequences "${all[0]}" --output outputs/bonn-adapt-smoke
flock -u 9
while true; do
    ready=()
    missing=0
    for seq in "${all[@]}"; do
        [[ -s outputs/bonn-adapt-full/$seq.csv ]] && continue
        missing=$((missing+1))
        if [[ -s outputs/bonn-disparity-full/$seq.csv ]]; then ready+=("$seq"); fi
    done
    ((missing == 0)) && exit 0
    if ((${#ready[@]})); then
        flock 9
        "$p" "$app" --sequences "${ready[@]}" --output outputs/bonn-adapt-full
        flock -u 9
    else
        sleep 10
    fi
done
