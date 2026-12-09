#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for sensor in tango_bottom c2; do
    for seq in bs bf; do
        if [[ -s outputs/penn-readout-landscape/$sensor/$seq/complete ]]; then continue; fi
        until [[ -s outputs/penn-gyro-readout-v2/test/$sensor/$seq/complete ]]; do sleep 10; done
        cmd=(.venv/bin/python scripts/registration/recent/penn_readout_landscape.py "$sensor" "$seq")
        if [[ $seq == bs ]]; then "${cmd[@]}" --smoke; fi
        "${cmd[@]}"
    done
done
