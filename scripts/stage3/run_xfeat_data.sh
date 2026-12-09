#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration:$PWD/scripts/registration/recent"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
app=(.venv/bin/python scripts/stage3/xfeat_data.py)
flock outputs/edge-experiments.lock "${app[@]}" --sequence 1 --smoke
for seq in 1 2 3 4 5 6 7 8 9 10; do
  flock outputs/edge-experiments.lock "${app[@]}" --sequence "$seq"
done
