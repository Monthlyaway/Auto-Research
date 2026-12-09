#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
app=(.venv/bin/python scripts/registration/recent/rsvi_patch2pix_pose.py)
for seq in "$@"; do
    until [[ -s outputs/rsvi-patch2pix/seq$seq/cam1/stride20/complete && -s outputs/rsvi-loma-solver/seq$seq/cam1/stride20/MSAC/099-ac_rs_7direct.json ]]; do sleep 8; done
    if [[ $seq == 1 ]]; then "${app[@]}" --sequence 1 --smoke; fi
    "${app[@]}" --sequence "$seq"
done
