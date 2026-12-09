#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/scripts/stage3:$PWD/scripts/registration:$PWD/scripts/registration/recent:$PWD/artifacts/rs-roma-pkg"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec artifacts/modern-env/bin/python -u scripts/stage4/profile_refiner.py "$@"
