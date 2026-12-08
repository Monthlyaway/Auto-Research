#!/usr/bin/env bash
set -euo pipefail
p=.venv/bin/python
app=scripts/registration/recent/movi_geometry.py
exec 9>outputs/edge-experiments.lock
for split in validation test; do
    while [[ ! -f data/movi_e/256x256/1.0.0/$split-manifest.json ]]; do sleep 10; done
    flock 9
    for head in camera ray; do
        if [[ $split == validation ]]; then
            "$p" "$app" --smoke --split "$split" --head "$head" --output "outputs/movi-depth-smoke-$head"
        fi
        "$p" "$app" --split "$split" --head "$head" --output "outputs/movi-depth-$split-$head"
    done
    flock -u 9
done
