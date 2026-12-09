#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
transport='ssh -F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes'
peer=ycy/auto-research/strong-baselines-v1
for sensor in tango_bottom c2; do
    for seq in as af bs bf; do
        tag=$sensor/$seq
        src=outputs/penn-replay-frames/$tag
        d=outputs/penn-precision/$tag
        if [[ -s $d/synced ]]; then continue; fi
        until [[ -s outputs/penn-matches/$tag/synced ]]; do sleep 10; done
        mkdir -p "$src"
        rsync -a -e "$transport" "Edge-04:$peer/outputs/penn-frames/$tag/" "$src/"
        p=(artifacts/modern-env/bin/python scripts/registration/recent/penn_precision.py "$sensor" "$seq")
        (
          exec 9>outputs/5090-experiments.lock
          flock 9
          if [[ $seq == as && ! -s $d/config.json ]]; then "${p[@]}" --smoke; fi
          "${p[@]}"
        )
        sha256sum "$d"/*.npz "$d/config.json" > "$d/cache.sha256"
        rsync -aR --exclude complete -e "$transport" "$d/" "Edge-04:$peer/"
        $transport Edge-04 "cd '$peer' && sha256sum --quiet -c '$d/cache.sha256'"
        rsync -aR -e "$transport" "$d/complete" "Edge-04:$peer/"
        date -u > "$d/synced"
        find "$src" -maxdepth 1 -type f -name '??????.png' -delete
    done
done
