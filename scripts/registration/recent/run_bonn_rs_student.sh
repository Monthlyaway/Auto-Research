#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration:$PWD/scripts/registration/recent"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=.venv/bin/python
app=scripts/registration/recent/bonn_patch_student.py
until [[ -s outputs/rsvi-student-eval/selection.json ]]; do sleep 10; done
scenes=$("$p" -c 'from fetch_bonn import DYNAMIC; print(" ".join(["static_close_far","static",*DYNAMIC]))')
for seq in $scenes; do
    until [[ -s outputs/bonn-rs/$seq/stride20/solve.complete ]]; do sleep 10; done
    (
        exec 9>outputs/edge-experiments.lock
        flock 9
        if [[ $seq == static_close_far ]]; then "$p" "$app" predict --sequence "$seq" --smoke; fi
        "$p" "$app" predict --sequence "$seq"
    )
    if [[ $seq == static_close_far ]]; then "$p" "$app" fit --sequence "$seq" --smoke; fi
    "$p" "$app" fit --sequence "$seq"
done
