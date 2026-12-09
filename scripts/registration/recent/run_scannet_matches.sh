#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
peer=ycy/auto-research/strong-baselines-v1
transport='ssh -F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes'
until [[ -s data/scannet1500/manifest.json ]]; do sleep 6; done
for family in romav2 affineloma; do
    app=(artifacts/modern-env/bin/python scripts/registration/recent/scannet_transfer_match.py "$family")
    (
      exec 9>outputs/5090-experiments.lock
      flock 9
      "${app[@]}" --smoke
      "${app[@]}"
    )
    d=outputs/scannet1500-matches/$family
    sha256sum "$d"/*.npz "$d/config.json" > "$d/cache.sha256"
    rsync -aR --exclude complete -e "$transport" "$d/" "Edge-04:$peer/"
    ssh -F ~/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes Edge-04 "cd '$peer' && sha256sum --quiet -c '$d/cache.sha256'"
    rsync -aR -e "$transport" "$d/complete" data/scannet1500/{manifest.json,test.npz} "Edge-04:$peer/"
done
