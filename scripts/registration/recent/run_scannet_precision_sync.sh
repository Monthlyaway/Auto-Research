#!/usr/bin/env bash
set -euo pipefail
peer=/home/agiuser/ycy/auto-research/strong-baselines-v1
transport='ssh -F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes'
for preset in fast turbo scannet1500; do
    dir=outputs/scannet-precision/$preset
    if [[ -s $dir/synced ]]; then continue; fi
    until [[ -s $dir/complete ]]; do sleep 10; done
    sha256sum "$dir"/*.npz "$dir/config.json" > "$dir/inputs.sha256"
    rsync -aR --exclude complete -e "$transport" "$dir/" "Edge-04:$peer/"
    $transport Edge-04 "cd '$peer' && sha256sum --quiet -c '$dir/inputs.sha256'"
    rsync -aR -e "$transport" "$dir/complete" "Edge-04:$peer/"
    date -u +%FT%TZ > "$dir/synced"
done
