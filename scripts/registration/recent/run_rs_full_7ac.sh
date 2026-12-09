#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum --quiet -c artifacts/rsvi-direct-ba/manifest.sha256
app=(.venv/bin/python scripts/registration/recent/rsvi_full_7ac.py)
for seq in "$@"; do
    if [[ $seq == 1 ]]; then "${app[@]}" --sequence 1 --smoke; fi
    "${app[@]}" --sequence "$seq"
done
