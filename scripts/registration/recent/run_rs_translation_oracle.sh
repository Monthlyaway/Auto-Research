#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sample=$1
base=outputs
full=outputs/rsvi-fit-bearings
if [[ $sample == duration ]]; then base=outputs/rsvi-duration; full=outputs/rsvi-fit-duration; fi
for seq in {1..10}; do
    until [[ -s "$full/seq$seq/cam1/stride20/099.json" ]] && [[ $(find "$full/seq$seq/cam1/stride20" -name '[0-9][0-9][0-9].json' | wc -l) == 100 ]]; do sleep 8; done
    app=(.venv/bin/python scripts/registration/recent/rsvi_translation_oracle.py --sequence "$seq" --cache "$base/rsvi-roma" --solvers "$base/rsvi-solver" --full "$full")
    dst=outputs/rsvi-translation-$sample
    if [[ $seq == 1 ]]; then "${app[@]}" --output "$dst-smoke" --smoke; fi
    "${app[@]}" --output "$dst"
done
