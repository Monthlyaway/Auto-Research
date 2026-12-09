#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
app=(.venv/bin/python scripts/registration/recent/rsvi_sparse_five.py)
if [[ ! -s outputs/rsvi-sparse-five-smoke/seq6/cam1/stride10/000.json ]]; then
    flock outputs/edge-experiments.lock "${app[@]}" --sequence 6 --smoke --output outputs/rsvi-sparse-five-smoke
fi
for seq in {6..10}; do
    if [[ ! -f outputs/rsvi-sparse-five/seq$seq/cam1/stride20/complete ]]; then
        flock outputs/edge-experiments.lock "${app[@]}" --sequence "$seq"
    fi
done
