#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for seq in "$@"; do
    until [[ -s outputs/rsvi-target-swap/seq$seq/cam1/stride20/complete ]] && [[ $(find outputs/rsvi-target-swap/seq$seq/cam1/stride20 -name '*.npz' | wc -l) == 100 ]]; do sleep 8; done
    app=(.venv/bin/python scripts/registration/recent/rsvi_target_swap_fit.py --sequence "$seq")
    if [[ $seq == 1 ]]; then "${app[@]}" --smoke --output outputs/rsvi-swap-fit-smoke; fi
    "${app[@]}"
done
