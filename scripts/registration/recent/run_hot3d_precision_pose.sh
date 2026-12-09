#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mapfile -t seqs < <(python3 -c 'import json;print("\n".join(r["sequence"] for r in json.load(open("results/hot3d_selection/clips.json"))["clips"]))')
[[ ${#seqs[@]} == 54 ]]
for seq in "${seqs[@]}"; do
    if [[ -s outputs/hot3d-precision-solvers/$seq/complete ]]; then continue; fi
    until [[ -s outputs/hot3d-precision/$seq/complete ]]; do sleep 5; done
    cmd=(.venv/bin/python "$script_dir/hot3d_precision_pose.py" "$seq")
    if [[ $seq == "${seqs[0]}" ]]; then "${cmd[@]}" --smoke; fi
    "${cmd[@]}"
done
