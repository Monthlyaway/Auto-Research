#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=.venv/bin/python
app=scripts/registration/recent/rsvi_visual.py
"$p" "$app" --sequence 1 --camera cam1 --stride 10 --smoke --output outputs/rsvi-visual-smoke
for seq in {1..10}; do
    for stride in 10 20; do
        for cam in cam1 cam0; do
            path="outputs/rsvi-solver/seq$seq/$cam/stride$stride/MSAC"
            until [[ $(find "$path" -maxdepth 1 -name '*-gs_5pt.json' 2>/dev/null | wc -l) == 100 ]]; do sleep 8; done
            "$p" "$app" --sequence "$seq" --camera "$cam" --stride "$stride"
        done
    done
done
