#!/usr/bin/env bash
set -euo pipefail
root=outputs/camflow-gyro-adapt-v1
p=.venv/bin/python
r=scripts/registration/recent
if [[ ${1:-full} == smoke ]]; then
    args=(--archive artifacts/recent/ghof-smoke.zip --smoke --micro 2 --workers 1 --output outputs/adapt-smoke-v1)
    "$p" "$r/adapt_camflow.py" "${args[@]}" --stop-after-step 1
    "$p" "$r/adapt_camflow.py" "${args[@]}"
    exit
fi
exec 9>outputs/edge-experiments.lock
flock 9
"$p" "$r/adapt_camflow.py" --output "$root" --micro 2 --workers 4
"$p" "$r/confirmation.py" --dataset ghof --model camflow --checkpoint "$root/best.pt" --output "$root/ghof-254.csv"
"$p" "$r/confirmation.py" --dataset ca --model camflow --checkpoint "$root/best.pt" --output "$root/ca-shards"
