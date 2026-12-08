#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
p=artifacts/modern-env/bin/python
transport='ssh -F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes'
for seq in "$@"; do
    (
        exec 9>outputs/5090-experiments.lock
        flock 9
        app=("$p" scripts/registration/recent/rsvi_target_swap.py --sequence "$seq")
        if [[ $seq == 1 ]]; then "${app[@]}" --smoke --output outputs/rsvi-target-swap-smoke; fi
        "${app[@]}"
    )
    rsync -aR -e "$transport" "outputs/rsvi-target-swap/seq$seq" Edge-04:ycy/auto-research/strong-baselines-v1/
done
