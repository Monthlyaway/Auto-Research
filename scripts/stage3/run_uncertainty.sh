#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/scripts/registration/recent:$PWD/scripts/registration"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 9>outputs/edge-experiments.lock
flock 9
app=(.venv/bin/python scripts/stage3/train_uncertainty.py)
"${app[@]}" --seed 47 --smoke --output outputs/stage3-uncertainty-smoke
for seed in 47 89 131; do
    "${app[@]}" --seed "$seed"
done
