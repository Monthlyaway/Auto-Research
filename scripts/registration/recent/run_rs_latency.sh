#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 9>outputs/edge-experiments.lock
flock 9
app=(.venv/bin/python scripts/registration/recent/rsvi_latency.py)
"${app[@]}" --smoke --output outputs/rsvi-deployed-latency-smoke
"${app[@]}"
