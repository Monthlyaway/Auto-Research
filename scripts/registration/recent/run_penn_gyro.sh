#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for sensor in tango_bottom c2; do
  for stage in calibrate test; do
    seqs=(as af)
    if [[ $stage == test ]]; then seqs+=(bs bf); fi
    for seq in "${seqs[@]}"; do
      cell=outputs/penn-gyro-readout-v2/$stage/$sensor/$seq
      if [[ -s $cell/complete ]]; then continue; fi
      until [[ -s outputs/penn-precision/$sensor/$seq/complete ]]; do sleep 10; done
      cmd=(.venv/bin/python scripts/registration/recent/penn_gyro_readout.py "$stage" "$sensor" "$seq")
      if [[ $seq == as ]]; then "${cmd[@]}" --smoke; fi
      "${cmd[@]}"
    done
  done
done
