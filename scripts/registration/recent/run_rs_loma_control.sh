#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=.venv/bin/python
for seq in {1..10}; do
    for cam in cam0 cam1; do
        for stride in 10 20; do
            args=(--sequence "$seq" --camera "$cam" --stride "$stride" --cache outputs/rsvi-loma)
            file="outputs/rsvi-loma/seq$seq/$cam/stride$stride/acs.h5"
            until "$p" -c 'import sys,h5py; f=h5py.File(sys.argv[1]); sys.exit(0 if f.attrs["complete"] else 1)' "$file" 2>/dev/null; do sleep 10; done
            if [[ "$seq/$cam/$stride" == "1/cam0/10" ]]; then
                "$p" scripts/registration/recent/rsvi_solve.py "${args[@]}" --output outputs/rsvi-loma-solver --smoke
            fi
            "$p" scripts/registration/recent/rsvi_solve.py "${args[@]}" --output outputs/rsvi-loma-solver
            "$p" scripts/registration/recent/rsvi_gyro.py "${args[@]}" --output outputs/rsvi-loma-gyro
            "$p" scripts/registration/recent/rsvi_visual.py "${args[@]}" --solvers outputs/rsvi-loma-solver --output outputs/rsvi-loma-visual
        done
    done
done
