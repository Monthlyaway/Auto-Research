#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=outputs/rsvi-synthetic-release
app=(.venv/bin/python scripts/registration/recent/rsvi_synthetic_fit.py)
for trial in {0..49}; do
    until [[ -s "$out/ac_rs_7direct/$trial.csv" ]]; do sleep 5; done
    if [[ ! -s "$out/refit/$trial.json" ]]; then "${app[@]}" fit --trial "$trial"; fi
    echo "fitted $trial"
done
for method in gs_5pt dai_20pt dai_44pt; do
    until [[ -s "$out/$method/49.csv" ]]; do sleep 5; done
done
"${app[@]}" report
