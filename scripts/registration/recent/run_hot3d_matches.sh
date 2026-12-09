#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/hot3d-camera:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
bash scripts/registration/recent/setup_hot3d_camera.sh
mapfile -t jobs < <(python3 -c 'import json;print("\n".join(str(r["clip"])+" "+r["sequence"] for r in json.load(open("results/hot3d_selection/clips.json"))["clips"]))')
[[ ${#jobs[@]} == 54 ]]
peer=~/ycy/auto-research/strong-baselines-v1
transport='ssh -F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes'
for row in "${jobs[@]}"; do
    read -r id seq <<< "$row"
    out=outputs/hot3d-matches/$seq
    if [[ -f $out/synced ]]; then continue; fi
    printf -v tarname 'clip-%06d.tar' "$id"
    file=data/hot3d-clips/$tarname
    until $transport Edge-04 "test -s '$peer/$file'"; do sleep 10; done
    mkdir -p data/hot3d-clips
    rsync -a --partial -e "$transport" "Edge-04:$peer/$file" data/hot3d-clips/
    flock outputs/5090-experiments.lock artifacts/modern-env/bin/python scripts/registration/recent/hot3d_match.py --clip "$id"
    sha256sum "$out"/*.npz "$out/config.json" > "$out/cache.sha256"
    rsync -aR --exclude complete -e "$transport" "$out/" "Edge-04:$peer/"
    $transport Edge-04 "cd '$peer' && sha256sum --quiet -c '$out/cache.sha256' && sha256sum '$file'"
    rsync -aR -e "$transport" "$out/complete" "Edge-04:$peer/"
    # The SHA-verified source archive remains on Edge-04. Release this staging copy.
    rm -- "$file"
    touch "$out/synced"
done
