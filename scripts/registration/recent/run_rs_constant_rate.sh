#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mode=$1
shift
case "$mode" in
    release) cache=outputs/rsvi-roma; solvers=outputs/rsvi-solver ;;
    duration) cache=outputs/rsvi-duration/rsvi-roma; solvers=outputs/rsvi-duration/rsvi-solver ;;
    romav2) cache=outputs/rsvi-romav2; solvers=outputs/rsvi-romav2-solver ;;
    *) exit 2 ;;
esac
for seq in "$@"; do
    for gap in 10 20; do
        path="$solvers/seq$seq/cam1/stride$gap/MSAC"
        until [[ -s "$path/099-ac_rs_7direct.json" ]] && [[ $(find "$path" -name '???-ac_rs_7direct.json' | wc -l) == 100 ]]; do sleep 8; done
    done
    app=(.venv/bin/python scripts/registration/recent/rsvi_constant_rate.py --sequence "$seq" --cache "$cache" --solvers "$solvers")
    out="outputs/rsvi-constant-rate-$mode"
    if [[ $seq == 1 ]]; then "${app[@]}" --smoke --output "$out-smoke"; fi
    "${app[@]}" --output "$out"
done
