#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sample=$1
base=outputs
full=outputs/rsvi-fit-bearings
if [[ $sample == duration ]]; then
    base=outputs/rsvi-duration
    full=outputs/rsvi-fit-duration
fi
for seq in {1..10}; do
    until [[ -f "$full/seq$seq/cam1/stride20/099.json" ]] && [[ $(find "$full/seq$seq/cam1/stride20" -name '[0-9][0-9][0-9].json' | wc -l) == 100 ]]; do sleep 8; done
    app=(.venv/bin/python scripts/registration/recent/rsvi_angular_modes.py --full "$full" --cache "$base/rsvi-roma" --solvers "$base/rsvi-solver" --sequence "$seq")
    if [[ $seq == 1 ]]; then "${app[@]}" --output "outputs/rsvi-modes-$sample-smoke" --smoke; fi
    "${app[@]}" --output "outputs/rsvi-modes-$sample"
done
