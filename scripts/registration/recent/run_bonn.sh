#!/usr/bin/env bash
set -euo pipefail
p=.venv/bin/python
app=scripts/registration/recent/bonn_evaluate.py
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/artifacts/movi-geometry-deps:$PWD/scripts/registration${PYTHONPATH:+:$PYTHONPATH}"
mapfile -t sequences < <("$p" -c 'import sys; sys.path.insert(0,"scripts/registration/recent"); from fetch_bonn import DYNAMIC; print(*DYNAMIC, sep="\n")')
[[ ${#sequences[@]} == 24 ]]
exec 9>outputs/edge-experiments.lock
flock 9
for model in disparity camflow da3_sea sea_native; do
    "$p" "$app" --model "$model" --smoke --output "outputs/bonn-$model-smoke"
done
flock -u 9
while true; do
    complete=true
    for model in disparity camflow da3_sea sea_native; do
        ready=()
        for seq in "${sequences[@]}"; do
            [[ -s "outputs/bonn-$model-full/$seq.csv" ]] && continue
            complete=false
            if [[ -f "data/bonn/rgbd_bonn_$seq/.ready" ]]; then ready+=("$seq"); fi
        done
        if [[ ${#ready[@]} -gt 0 ]]; then
            flock 9
            "$p" "$app" --model "$model" --sequences "${ready[@]}" --output "outputs/bonn-$model-full"
            flock -u 9
        fi
    done
    if "$complete"; then exit 0; fi
    sleep 10
done
