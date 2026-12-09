#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
stage=$1
seqs=(1 2 6 7 8 9 10)
cmd=(.venv/bin/python scripts/registration/recent/rsvi_forward_precision.py "$stage")
if [[ $stage != solve ]]; then cmd=(flock outputs/edge-experiments.lock "${cmd[@]}"); fi
if [[ $stage == timing ]]; then seqs=({6..10}); fi
for seq in "${seqs[@]}"; do
    cell=outputs/rsvi-forward-precision/seq$seq/cam1/stride20
    if [[ $stage != match ]]; then until [[ -s $cell/match.complete ]]; do sleep 10; done; fi
    if [[ -s $cell/$stage.complete ]]; then continue; fi
    if [[ $seq == "${seqs[0]}" ]]; then "${cmd[@]}" --sequence "$seq" --smoke; fi
    "${cmd[@]}" --sequence "$seq"
done
