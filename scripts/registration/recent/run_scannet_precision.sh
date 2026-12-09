#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cmd=(flock outputs/5090-experiments.lock artifacts/modern-env/bin/python scripts/registration/recent/scannet_precision_match.py)
if [[ ! -f outputs/scannet-precision/scannet1500/0000.npz ]]; then "${cmd[@]}" --smoke; fi
"${cmd[@]}"
