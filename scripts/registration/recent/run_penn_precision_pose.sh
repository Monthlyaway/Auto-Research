#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for sensor in tango_bottom c2; do
    for sequence in as af bs bf; do
        tag=$sensor/$sequence
        until [[ -s outputs/penn-precision/$tag/complete && -s outputs/penn-solvers/$tag/complete ]]; do sleep 10; done
        if [[ -s outputs/penn-precision-solvers/$tag/complete ]]; then continue; fi
        run=(.venv/bin/python scripts/registration/recent/penn_precision_pose.py "$sensor" "$sequence")
        if [[ $sequence == as ]]; then "${run[@]}" --smoke; fi
        "${run[@]}"
    done
done
