#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cmd=(flock outputs/edge-experiments.lock .venv/bin/python scripts/registration/recent/rsvi_temporal_raw.py)
if [[ ! -s outputs/rsvi-temporal-raw/seq3/cam1/stride10/000.json ]]; then "${cmd[@]}" --sequence 3 --smoke; fi
for seq in {3..10}; do
    if [[ -s outputs/rsvi-temporal-raw/seq$seq/cam1/stride20/complete ]]; then continue; fi
    "${cmd[@]}" --sequence "$seq"
done
