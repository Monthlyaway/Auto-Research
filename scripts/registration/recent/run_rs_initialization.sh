#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mode=$1
sample=$2
shift 2
case $sample in
    release) cache=outputs/rsvi-roma; solvers=outputs/rsvi-solver; full=outputs/rsvi-fit-bearings;;
    duration) cache=outputs/rsvi-duration/rsvi-roma; solvers=outputs/rsvi-duration/rsvi-solver; full=outputs/rsvi-fit-duration;;
    loma|romav2) cache=outputs/rsvi-$sample; solvers=$cache-solver; full=outputs/rsvi-fit-$sample;;
    *) exit 2;;
esac
for seq in "$@"; do
    dst=outputs/rsvi-$mode-$sample
    until [[ -s "$full/seq$seq/cam0/stride20/099.json" ]] && [[ $(find "$full/seq$seq/cam0/stride20" -name '[0-9][0-9][0-9].json' | wc -l) == 100 ]]; do sleep 8; done
    app=(.venv/bin/python scripts/registration/recent/rsvi_initialization.py "$mode" --sequence "$seq" --cache "$cache" --solvers "$solvers" --full "$full")
    if [[ $seq == 1 ]]; then "${app[@]}" --output "$dst-smoke" --smoke; fi
    "${app[@]}" --output "$dst"
done
