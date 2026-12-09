#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration:$PWD/scripts/registration/recent"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 9>outputs/5090-experiments.lock
flock 9
for preset in affineloma mega1500 fast turbo precise; do
    app=(artifacts/modern-env/bin/python scripts/stage3/mega_pose.py "$preset")
    "${app[@]}" --smoke
    "${app[@]}"
done
