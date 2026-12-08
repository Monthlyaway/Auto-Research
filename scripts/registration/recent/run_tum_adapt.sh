#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
exe=artifacts/modern-env/bin/python
script=scripts/registration/recent/tum_adapt_readout.py
for seq in sitting_xyz walking_rpy structure_texture_near nostructure_texture_far; do
    while [[ ! -s outputs/tum-disparity-cache/dev/$seq/pairs.csv ]]; do sleep 5; done
done
exec 9>outputs/5090-experiments.lock
flock 9
"$exe" "$script" --output outputs/tum-adapt-smoke --smoke --stop-after 1
"$exe" "$script" --output outputs/tum-adapt-smoke --smoke
"$exe" "$script" --output outputs/tum-adapt-full
flock -u 9
for split in test control; do
    last=long_office_household
    if [[ $split == control ]]; then last=sitting_static; fi
    while [[ ! -s outputs/tum-disparity-cache/$split/$last/pairs.csv ]]; do sleep 5; done
    flock 9
    "$exe" "$script" --output outputs/tum-adapt-full --evaluate "$split"
    flock -u 9
done
