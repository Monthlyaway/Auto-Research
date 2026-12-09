#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/slim-overlay:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration:$PWD/scripts/registration/recent"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
for benchmark in scannet megadepth; do
    .venv/bin/python -u scripts/stage4/slim_pose_baseline.py "$benchmark"
done
