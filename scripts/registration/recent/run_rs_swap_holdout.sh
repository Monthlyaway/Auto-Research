#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
p=.venv/bin/python
for seq in "$@"; do
    for kind in loma romav2; do
        file="outputs/rsvi-$kind/seq$seq/cam1/stride20/acs.h5"
        until [[ -s "$file" ]] && "$p" -c 'import h5py,sys; h=h5py.File(sys.argv[1]); sys.exit(0 if h.attrs.get("complete",False) else 1)' "$file" 2>/dev/null; do sleep 8; done
    done
    (
        exec 9>outputs/edge-experiments.lock
        flock 9
        app=("$p" scripts/registration/recent/rsvi_target_swap.py --sequence "$seq")
        if [[ $seq == 3 ]]; then "${app[@]}" --smoke --output outputs/rsvi-target-swap-smoke; fi
        "${app[@]}"
    )
done
