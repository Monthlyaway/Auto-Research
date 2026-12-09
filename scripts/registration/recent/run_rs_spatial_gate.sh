#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration:$PWD/scripts/registration/recent"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
family=$1
case "$family" in
  tum) scenes=(seq{1..10});;
  office) scenes=(office1-{1..7});;
  bonn) read -r -a scenes <<< "$(.venv/bin/python -c 'from fetch_bonn import DYNAMIC; print(" ".join(["static","static_close_far",*DYNAMIC]))')";;
  *) exit 2;;
esac
app=(.venv/bin/python scripts/registration/recent/rsvi_spatial_gate.py --dataset "$family")
for scene in "${scenes[@]}"; do
    case "$family" in
        tum) ready=outputs/rsvi-far-gap-solvers/$scene/complete;;
        office) ready=outputs/openloris-solvers/$scene/complete;;
        bonn) ready=outputs/bonn-rs-romav2/$scene/stride20/solve.complete;;
    esac
    until [[ -s "$ready" ]]; do sleep 8; done
    if [[ $scene == "${scenes[0]}" ]]; then "${app[@]}" --scene "$scene" --smoke; fi
    "${app[@]}" --scene "$scene"
done
