#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
dataset=$1
if [[ $dataset == tum ]]; then sensors=(cam1); seqs=({1..10}); else sensors=(tango_bottom c2); seqs=(as af bs bf); fi
for sensor in "${sensors[@]}"; do
  for seq in "${seqs[@]}"; do
    cmd=(.venv/bin/python "$script_dir/rs_temporal_prior.py" "$dataset" "$sensor" "$seq")
    if [[ $seq == "${seqs[0]}" ]]; then "${cmd[@]}" --smoke; fi
    "${cmd[@]}"
  done
done
