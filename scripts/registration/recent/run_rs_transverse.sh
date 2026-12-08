#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mode=$1
shift
case "$mode" in
    release) cache=outputs/rsvi-roma; solver=outputs/rsvi-solver; parent=outputs/rsvi-fit-bearings ;;
    duration) cache=outputs/rsvi-duration/rsvi-roma; solver=outputs/rsvi-duration/rsvi-solver; parent=outputs/rsvi-fit-duration ;;
    romav2) cache=outputs/rsvi-romav2; solver=outputs/rsvi-romav2-solver; parent=outputs/rsvi-fit-romav2 ;;
    *) exit 2 ;;
esac
for seq in "$@"; do
    for gap in 10 20; do
        path="$parent/seq$seq/cam1/stride$gap"
        until [[ -s "$path/099.json" ]] && [[ $(find "$path" -name '???.json' | wc -l) == 100 ]]; do sleep 8; done
    done
    app=(.venv/bin/python scripts/registration/recent/rsvi_transverse.py --sequence "$seq" --cache "$cache" --solvers "$solver" --parent "$parent")
    dst=outputs/rsvi-transverse-$mode
    if [[ $seq == 1 ]]; then "${app[@]}" --output "$dst-smoke" --smoke; fi
    "${app[@]}" --output "$dst"
done
