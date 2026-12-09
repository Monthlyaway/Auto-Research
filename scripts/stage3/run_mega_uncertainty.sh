#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration:$PWD/scripts/registration/recent"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
app=(artifacts/modern-env/bin/python scripts/stage3/mega_uncertainty.py)
flock outputs/5090-experiments.lock "${app[@]}" predict --smoke
"${app[@]}" fit --smoke --workers 1
flock outputs/5090-experiments.lock "${app[@]}" predict
"${app[@]}" fit
