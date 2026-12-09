#!/bin/bash
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$PWD/artifacts/upstream/xfeat:$src/stage3:$src/registration:$src/registration/recent:$PWD/artifacts/rs-roma-pkg"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "${RESEARCH_PYTHON:-.venv/bin/python}" -u "$src/stage4/train_xfeat_local.py"
