#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration:$PWD/scripts/registration/recent"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
app=(.venv/bin/python scripts/stage3/xfeat_student.py)
exec 9>outputs/edge-experiments.lock
flock 9
"${app[@]}" --seed 47 --smoke
for seed in 47 89 131; do "${app[@]}" --seed "$seed"; done
