#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
transport='ssh -F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes'
peer=ycy/auto-research/strong-baselines-v1
for sensor in tango_bottom c2; do
    for seq in as af bs bf; do
        src=outputs/penn-frames/$sensor/$seq
        dest=outputs/penn-matches/$sensor/$seq
        if [[ -s $dest/synced ]]; then continue; fi
        until $transport Edge-04 "test -s '$peer/$src/complete'"; do sleep 12; done
        mkdir -p "$src" data/penncosyvio/tools
        rsync -a -e "$transport" "Edge-04:$peer/$src/" "$src/"
        rsync -a -e "$transport" "Edge-04:$peer/data/penncosyvio/tools/" data/penncosyvio/tools/
        p=(artifacts/modern-env/bin/python scripts/registration/recent/penn_match.py "$sensor" "$seq")
        (
          exec 9>outputs/5090-experiments.lock
          flock 9
          if [[ $seq == as && ! -s $dest/config.json ]]; then "${p[@]}" --smoke; fi
          "${p[@]}"
        )
        sha256sum "$dest"/*.npz "$dest/config.json" > "$dest/cache.sha256"
        rsync -aR --exclude complete -e "$transport" "$dest/" "Edge-04:$peer/"
        $transport Edge-04 "cd '$peer' && sha256sum --quiet -c '$dest/cache.sha256'"
        rsync -aR -e "$transport" "$dest/complete" "Edge-04:$peer/"
        date -u > "$dest/synced"
        # The full rectified frames and raw videos remain on Edge. Free local staging only.
        find "$src" -maxdepth 1 -type f -name '??????.png' -delete
    done
done
