#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for sensor in tango_bottom c2; do
    for seq in as af bs bf; do
        until [[ -s outputs/penn-matches/$sensor/$seq/complete ]]; do sleep 12; done
        if [[ -s outputs/penn-solvers/$sensor/$seq/complete ]]; then continue; fi
        p=(.venv/bin/python scripts/registration/recent/penn_pose.py "$sensor" "$seq")
        if [[ $seq == as ]]; then "${p[@]}" --smoke; fi
        "${p[@]}"
    done
done
