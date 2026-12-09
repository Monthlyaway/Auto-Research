#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
app=(.venv/bin/python scripts/registration/recent/rsvi_fast_dense.py)
flock outputs/edge-experiments.lock "${app[@]}" --sequences 6 --smoke --output outputs/rsvi-fast-dense-smoke
for seq in {6..10}; do
    flock outputs/edge-experiments.lock "${app[@]}" --sequences "$seq"
done
