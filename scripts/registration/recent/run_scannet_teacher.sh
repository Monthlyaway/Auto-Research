#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
p=(artifacts/modern-env/bin/python scripts/registration/recent/scannet_teacher_match.py)
d=outputs/scannet1500-teacher
if [[ ! -s $d/0000.npz ]]; then flock outputs/5090-experiments.lock "${p[@]}" --begin 0 --end 1; fi
transport='ssh -F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes'
peer=ycy/auto-research/strong-baselines-v1
for ((i=0;i<1500;i+=100)); do
    printf -v last '%04d' "$((i+99))"
    if [[ ! -s $d/$last.npz || $i -eq 1400 && ! -s $d/complete ]]; then
        flock outputs/5090-experiments.lock "${p[@]}" --begin "$i" --end "$((i+100))"
    fi
    rsync -aR --exclude complete -e "$transport" "$d/" "Edge-04:$peer/"
done
sha256sum "$d"/*.npz "$d/config.json" > "$d/cache.sha256"
rsync -aR -e "$transport" "$d/cache.sha256" "Edge-04:$peer/"
$transport Edge-04 "cd '$peer' && sha256sum --quiet -c '$d/cache.sha256'"
rsync -aR -e "$transport" "$d/complete" "Edge-04:$peer/"
