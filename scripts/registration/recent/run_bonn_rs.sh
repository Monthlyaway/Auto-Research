#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration:$PWD/scripts/registration/recent"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
p=.venv/bin/python
stage=$1
scenes=$("$p" -c 'from fetch_bonn import DYNAMIC; print(" ".join(["static_close_far","static",*DYNAMIC]))')
for seq in $scenes; do
    app=("$p" scripts/registration/recent/bonn_rs_pose.py "$stage" --sequence "$seq")
    if [[ $stage == match ]]; then
        (
            exec 9>outputs/edge-experiments.lock
            flock 9
            if [[ $seq == static_close_far ]]; then "${app[@]}" --smoke --output outputs/bonn-rs-smoke; fi
            "${app[@]}"
        )
    elif [[ $stage == solve ]]; then
        if [[ $seq == static_close_far ]]; then
            until [[ -s outputs/bonn-rs-smoke/$seq/stride10/000.npz ]]; do sleep 8; done
            "${app[@]}" --smoke --output outputs/bonn-rs-smoke
        fi
        until [[ -s outputs/bonn-rs/$seq/stride20/match.complete ]]; do sleep 8; done
        "${app[@]}"
    else
        exit 2
    fi
done
