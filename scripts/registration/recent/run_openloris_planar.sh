#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
app=(.venv/bin/python scripts/registration/recent/openloris_planar_readout.py)
for seq in {1..7}; do
    until [[ -s outputs/openloris-solvers/office1-$seq/complete ]]; do sleep 8; done
    if [[ $seq == 1 ]]; then "${app[@]}" --sequence 1 --smoke; fi
    "${app[@]}" --sequence "$seq"
done
