#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/hot3d-camera:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mapfile -t clips < <(python3 -c 'import json;print("\n".join(r["sequence"]+" "+r["path"].split("/")[-1] for r in json.load(open("results/hot3d_selection/clips.json"))["clips"]))')
[[ ${#clips[@]} == 54 ]]
peer=/home/agiuser/ycy/auto-research/strong-baselines-v1
transport='ssh -F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes'
for row in "${clips[@]}"; do
    read -r seq filename <<< "$row"
    out=outputs/hot3d-precision/$seq
    if [[ -s $out/synced ]]; then continue; fi
    file=data/hot3d-clips/$filename
    rsync -a --partial -e "$transport" "Edge-04:$peer/$file" data/hot3d-clips/
    cmd=(flock outputs/5090-experiments.lock artifacts/modern-env/bin/python scripts/registration/recent/hot3d_precision.py "$seq")
    if [[ "$row" == "${clips[0]}" ]] && [[ ! -s $out/complete ]]; then "${cmd[@]}" --smoke; fi
    "${cmd[@]}"
    sha256sum "$out"/*.npz "$out/config.json" > "$out/cache.sha256"
    rsync -aR --exclude complete -e "$transport" "$out/" "Edge-04:$peer/"
    $transport Edge-04 "cd '$peer' && sha256sum --quiet -c '$out/cache.sha256' && sha256sum '$file'" | sha256sum --check --status
    rsync -aR -e "$transport" "$out/complete" "Edge-04:$peer/"
    rm -- "$file"
    date -u +%FT%TZ > "$out/synced"
done
