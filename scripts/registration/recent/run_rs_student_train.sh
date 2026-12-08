#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
peer=ycy/auto-research/strong-baselines-v1
transport='ssh -F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes'
ssh_args=(-F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes)
p=artifacts/modern-env/bin/python
app=scripts/registration/recent/rsvi_patch_student.py
for seq in 1 2 3; do
    for root in rsvi-student-input rsvi-target-swap; do
        for gap in 10 20; do
            dir="outputs/$root/seq$seq/cam1/stride$gap"
            if [[ $root == rsvi-target-swap && $seq != 3 ]]; then
                test -s "$dir/complete"
            else
                until ssh "${ssh_args[@]}" Edge-04 "test -s '$peer/$dir/complete'"; do sleep 8; done
                rsync -aR -e "$transport" "Edge-04:$peer/./$dir/" ./
            fi
        done
    done
    if [[ $seq == 1 ]]; then
        ( exec 9>outputs/5090-experiments.lock; flock 9; "$p" "$app" --seed 47 --smoke --output outputs/rsvi-student-train-smoke )
    fi
done
for seed in 47 89 131; do
    ( exec 9>outputs/5090-experiments.lock; flock 9; "$p" "$app" --seed "$seed" )
    d=outputs/rsvi-student-train/seed$seed
    rsync -aR -e "$transport" "$d" Edge-04:$peer/
done
