#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration:$PWD/scripts/registration/recent"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
app=(.venv/bin/python scripts/stage3/uncertainty_pose.py)
cell() {
    flock outputs/edge-experiments.lock "${app[@]}" predict "$@"
    "${app[@]}" fit "$@"
}
cell --sequence 4 --seed 47 --smoke
for seed in 47 89 131; do
    for seq in 4 5; do cell --sequence "$seq" --seed "$seed"; done
done
"${app[@]}" select
for seq in {6..10}; do cell --sequence "$seq" --split test; done
