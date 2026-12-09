#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for seq in {1..10}; do
    if [[ -s outputs/rsvi-distributed-precision/seq$seq/cam1/stride20/complete ]]; then continue; fi
    cmd=(flock outputs/edge-experiments.lock .venv/bin/python scripts/registration/recent/rsvi_distributed_precision.py "$seq")
    if [[ $seq == 1 && ! -s outputs/rsvi-distributed-precision/seq1/cam1/stride10/000-turbo.json ]]; then "${cmd[@]}" --smoke; fi
    "${cmd[@]}"
done
