#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/scripts/stage3:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration:$PWD/scripts/registration/recent"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
app=(artifacts/modern-env/bin/python scripts/stage4/mega_dense_refit.py)
for preset in fast mega1500; do
    flock outputs/5090-experiments.lock "${app[@]}" "$preset" observe
    "${app[@]}" "$preset" fit
done
