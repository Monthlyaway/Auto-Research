#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cmd=(.venv/bin/python scripts/registration/recent/rsvi_shared_exposure.py)
if [[ ! -s outputs/rsvi-shared-exposure-smoke/seq1/complete ]]; then
    "${cmd[@]}" --sequence 1 --smoke --output outputs/rsvi-shared-exposure-smoke
fi
for seq in {1..10}; do
    if [[ -s outputs/rsvi-shared-exposure/seq$seq/complete ]]; then continue; fi
    "${cmd[@]}" --sequence "$seq"
done
