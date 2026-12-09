#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
family=$1
until [[ -s outputs/scannet1500-matches/$family/complete && -s data/scannet1500/test.npz ]]; do sleep 10; done
app=(.venv/bin/python scripts/registration/recent/scannet_transfer_pose.py "$family")
"${app[@]}" --smoke
"${app[@]}"
