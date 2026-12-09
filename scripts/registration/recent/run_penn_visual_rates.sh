#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for sensor in tango_bottom c2; do
  for seq in as af bs bf; do
    if [[ -s outputs/penn-visual-rates/$sensor/$seq/complete ]]; then continue; fi
    cmd=(.venv/bin/python scripts/registration/recent/penn_visual_rates.py "$sensor" "$seq")
    if [[ $seq == as ]]; then "${cmd[@]}" --smoke; fi
    "${cmd[@]}"
  done
done
