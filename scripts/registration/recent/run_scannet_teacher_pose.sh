#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
p=(.venv/bin/python scripts/registration/recent/scannet_teacher_pose.py)
d=outputs/scannet1500-teacher
for ((i=0;i<1500;i+=100)); do
    printf -v last '%04d' "$((i+99))"
    until [[ -s $d/$last.npz && -s $d/config.json ]]; do sleep 10; done
    if [[ $i -eq 1400 ]]; then until [[ -s $d/complete ]]; do sleep 10; done; fi
    if [[ $i -eq 0 ]]; then "${p[@]}" --begin 0 --end 1; fi
    "${p[@]}" --begin "$i" --end "$((i+100))"
done
