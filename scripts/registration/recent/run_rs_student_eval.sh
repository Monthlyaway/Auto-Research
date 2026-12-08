#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
app=(.venv/bin/python scripts/registration/recent/rsvi_student_eval.py)
run_seq() {
    local seq=$1
    shift
    until [[ -s outputs/rsvi-student-input/seq$seq/cam1/stride20/complete ]]; do sleep 8; done
    ( exec 9>outputs/edge-experiments.lock; flock 9; "${app[@]}" predict --sequence "$seq" "$@" )
    "${app[@]}" fit --sequence "$seq" "$@"
}
for seed in 47 89 131; do
    until [[ -s outputs/rsvi-student-train/seed$seed/epoch-30.pt && -s outputs/rsvi-student-train/seed$seed/complete ]]; do sleep 8; done
    for seq in 4 5; do run_seq "$seq" --split validation --seed "$seed"; done
done
"${app[@]}" select
for seq in {6..10}; do run_seq "$seq" --split test; done
