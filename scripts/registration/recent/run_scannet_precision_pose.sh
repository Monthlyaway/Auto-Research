#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
for preset in fast turbo scannet1500; do
  if [[ -s outputs/scannet-precision-solvers/$preset/complete ]]; then continue; fi
  until [[ -s outputs/scannet-precision/$preset/complete ]]; do sleep 10; done
  cmd=(.venv/bin/python "$script_dir/scannet_precision_pose.py" "$preset")
  "${cmd[@]}" --smoke
  "${cmd[@]}"
done
