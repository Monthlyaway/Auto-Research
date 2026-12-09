#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
transport='ssh -F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes'
peer="Edge-04:/home/agiuser/ycy/auto-research/strong-baselines-v1"
media=$(mktemp -d /dev/shm/autoresearch-penn-dfrsc.XXXXXXXX)
trap 'rm -rf -- "$media"' EXIT
for seq in as af bs bf; do
    for sensor in tango_bottom c2; do
        tag=$sensor/$seq
        cell=outputs/penn-dfrsc/$tag
        if [[ -s $cell/synced ]]; then continue; fi
        if [[ ! -s $cell/complete ]]; then
            mkdir -p "$media/$tag"
            rsync -a --partial -e "$transport" "$peer/data/penncosyvio/$tag/seq_$seq.mp4" "$peer/data/penncosyvio/$tag/timestamps.txt" "$media/$tag/"
            if [[ $seq == as ]]; then
                read -r left right < <(python3 -c 'import json,sys; s=json.load(open(sys.argv[1]))["selection"]; i=s["anchors"][0]; j=i+s["gaps"][0]; print(f"{i:06d}.png",f"{j:06d}.png")' "outputs/penn-matches/$tag/config.json")
                rsync -a -e "$transport" "$peer/outputs/penn-frames/$tag/$left" "$peer/outputs/penn-frames/$tag/$right" "$media/$tag/"
            fi
            cmd=(flock outputs/5090-experiments.lock artifacts/modern-env/bin/python scripts/registration/recent/penn_dfrsc.py "$sensor" "$seq" --media "$media/$tag")
            if [[ $seq == as && ! -s $cell/raw_replay.json ]]; then "${cmd[@]}" --smoke; fi
            "${cmd[@]}"
            rm -rf -- "$media/$tag"
        fi
        sha256sum "$cell"/*.npz "$cell/config.json" > "$cell/observations.sha256"
        rsync -aR --exclude frames --exclude complete -e "$transport" "$cell/" "$peer/"
        $transport Edge-04 "cd /home/agiuser/ycy/auto-research/strong-baselines-v1 && sha256sum --quiet -c '$cell/observations.sha256'"
        rsync -aR -e "$transport" "$cell/complete" "$peer/"
        date -u +%FT%TZ > "$cell/synced"
    done
done
