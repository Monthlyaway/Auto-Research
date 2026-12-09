#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
stage=$1
app=(artifacts/modern-env/bin/python scripts/registration/recent/rsvi_hp_student.py "$stage")
if [[ "$stage" == student ]]; then
    mkdir -p outputs/rsvi-student-eval
    peer=ycy/auto-research/strong-baselines-v1/outputs/rsvi-student-eval/selection.json
    until ssh -F ~/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes Edge-04 "test -s $peer"; do sleep 15; done
    rsync -a -e 'ssh -F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes' "Edge-04:$peer" outputs/rsvi-student-eval/
fi
for split in dev test; do
    (
        exec 9>outputs/5090-experiments.lock
        flock 9
        if [[ $split == dev ]]; then "${app[@]}" --split dev --smoke; fi
        "${app[@]}" --split "$split"
    )
done
