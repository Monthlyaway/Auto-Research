#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
stage=$1
p=(.venv/bin/python scripts/registration/recent/rsvi_temporal_precision.py "$stage")
out=outputs/rsvi-dfrsc-precision
if [[ $stage == accuracy ]]; then seqs=({3..10}); else
    out=outputs/rsvi-dfrsc-precision-timed
    seqs=({6..10})
    until [[ -s outputs/rsvi-dfrsc-precision/seq6/cam1/stride20/complete ]]; do sleep 15; done
fi
if [[ ! -s $out-smoke/seq${seqs[0]}/cam1/stride10/000.json ]]; then
    flock outputs/edge-experiments.lock "${p[@]}" --sequence "${seqs[0]}" --smoke --output "$out-smoke"
fi
for seq in "${seqs[@]}"; do
    if [[ $stage == timing ]]; then until [[ -s outputs/rsvi-dfrsc-precision/seq$seq/cam1/stride20/complete ]]; do sleep 10; done; fi
    if [[ ! -s $out/seq$seq/cam1/stride20/complete ]]; then
        flock outputs/edge-experiments.lock "${p[@]}" --sequence "$seq" --output "$out"
    fi
done
