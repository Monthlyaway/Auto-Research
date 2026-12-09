#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
for seq in as af bs bf; do
    for sensor in tango_bottom c2; do
        tag=$sensor/$seq
        if [[ -s outputs/penn-dfrsc-solvers/$tag/complete ]]; then continue; fi
        until [[ -s outputs/penn-dfrsc/$tag/complete ]]; do sleep 10; done
        cmd=(.venv/bin/python "$script_dir/penn_dfrsc_pose.py" "$sensor" "$seq")
        if [[ $seq == as ]]; then "${cmd[@]}" --smoke; fi
        "${cmd[@]}"
    done
done
