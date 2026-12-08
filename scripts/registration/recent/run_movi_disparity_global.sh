#!/usr/bin/env bash
set -euo pipefail
exec 9>outputs/edge-experiments.lock
flock 9
p=.venv/bin/python
r=scripts/registration/recent
cache=outputs/movi-disparity-v1
out=outputs/movi-disparity-global
model="$out/disparity_global-23"
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/artifacts/movi-geometry-deps${PYTHONPATH:+:$PYTHONPATH}"
"$p" "$r/movi_learn.py" --smoke --stop-after-epoch 1 --mode triangle_scalar --cache outputs/movi-disparity-smoke --output "$out/smoke"
"$p" "$r/movi_learn.py" --smoke --mode triangle_scalar --cache outputs/movi-disparity-smoke --output "$out/smoke"
"$p" "$r/movi_learn.py" --seed 23 --mode triangle_scalar --cache "$cache" --output "$model"
"$p" "$r/movi_learn.py" --runs "$model" outputs/movi-disparity-models/disparity-89 --cache "$cache" --output "$out/test.csv"
"$p" "$r/movi_disparity_transfer.py" --split dev --smoke --run "$model" --output "$out/tum-smoke"
for split in test control; do
    "$p" "$r/movi_disparity_transfer.py" --split "$split" --run "$model" --output "$out/tum-$split"
done
