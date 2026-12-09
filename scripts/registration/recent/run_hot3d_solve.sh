#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mapfile -t sequences < <(python3 -c 'import json;print("\n".join(r["sequence"] for r in json.load(open("results/hot3d_selection/clips.json"))["clips"]))')
[[ ${#sequences[@]} == 54 ]]
for seq in "${sequences[@]}"; do
    until [[ -s outputs/hot3d-matches/$seq/complete ]]; do sleep 12; done
    if [[ -s outputs/hot3d-solvers/$seq/complete ]]; then continue; fi
    app=(.venv/bin/python scripts/registration/recent/hot3d_pose.py --sequence "$seq")
    if [[ $seq == "${sequences[0]}" ]]; then "${app[@]}" --smoke; fi
    "${app[@]}"
done
