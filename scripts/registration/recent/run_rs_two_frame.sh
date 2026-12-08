#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mode=$1
shift
prefix=outputs/rsvi
if [[ $mode == duration ]]; then prefix=outputs/rsvi-duration/rsvi; fi
if [[ $mode == loma ]]; then prefix=outputs/rsvi-loma; fi
matches=$prefix-roma
if [[ $mode == loma ]]; then matches=$prefix; fi
flags=(--cache "$matches" --solvers "$prefix-solver")
if [[ $mode == depth ]]; then flags+=(--depth outputs/rsvi-depth); fi
for seq in "$@"; do
    until [[ -s "$prefix-solver"/seq$seq/cam0/stride20/MSAC/099-ac_rs_7direct.json && -s "$prefix-solver"/seq$seq/cam1/stride20/MSAC/099-ac_rs_7direct.json ]]; do sleep 8; done
    if [[ $mode == depth ]]; then
        until [[ -s outputs/rsvi-depth/seq$seq/cam0/stride20/099.npz ]]; do sleep 8; done
    fi
    app=(.venv/bin/python scripts/registration/recent/rsvi_two_frame.py --sequence "$seq" "${flags[@]}")
    if [[ $seq == 1 ]]; then "${app[@]}" --smoke --output "outputs/rsvi-fit-$mode-smoke"; fi
    "${app[@]}" --output "outputs/rsvi-fit-$mode"
done
