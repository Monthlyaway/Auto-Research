#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for seq in "$@"; do
    for gap in 10 20; do
        tag="seq$seq/cam1/stride$gap"
        until [[ -s outputs/rsvi-target-swap/$tag/complete && -s outputs/rsvi-loma-solver/$tag/MSAC/099-ac_rs_7direct.json ]]; do sleep 8; done
    done
    app=(.venv/bin/python scripts/registration/recent/rsvi_target_subset.py --sequence "$seq")
    if [[ $seq == 3 ]]; then "${app[@]}" --smoke --output outputs/rsvi-target-subset-holdout-smoke; fi
    "${app[@]}"
done
