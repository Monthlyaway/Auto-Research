#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for seq in {1..10}; do
    file=outputs/rsvi-loma/seq$seq/cam1/stride20/acs.h5
    until [[ -s "$file" ]] && .venv/bin/python -c 'import h5py,sys; f=h5py.File(sys.argv[1]); sys.exit(0 if f.attrs.get("complete",False) else 1)' "$file" 2>/dev/null; do sleep 8; done
    app=(.venv/bin/python scripts/registration/recent/rsvi_patch_data.py --sequence "$seq")
    if [[ $seq == 1 ]]; then "${app[@]}" --smoke --output outputs/rsvi-student-input-smoke; fi
    "${app[@]}"
done
