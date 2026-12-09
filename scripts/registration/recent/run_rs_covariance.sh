#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
p=(.venv/bin/python scripts/registration/recent/rsvi_covariance.py)
"${p[@]}" --sequence 1 --smoke --output outputs/rsvi-covariance-smoke
for seq in {1..10}; do "${p[@]}" --sequence "$seq"; done
