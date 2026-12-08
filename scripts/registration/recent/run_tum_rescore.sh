#!/usr/bin/env bash
set -euo pipefail
p=artifacts/modern-env/bin/python
app=scripts/registration/recent/tum_row_rescore.py
exec 9>outputs/5090-experiments.lock
flock 9
export PYTHONPATH="$PWD/artifacts/da3-deps${PYTHONPATH:+:$PYTHONPATH}"
if [[ $# == 0 ]]; then set -- sea da3; fi
for family in "$@"; do
    "$p" "$app" --family "$family" --split dev --smoke --output "outputs/tum-row-score-$family-smoke"
    for split in dev test control; do
        "$p" "$app" --family "$family" --split "$split" --output "outputs/tum-row-score-$family-$split"
    done
done
