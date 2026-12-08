#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
p=.venv/bin/python
for seq in {1..10}; do
    file="outputs/rsvi-roma/seq$seq/cam1/stride20/acs.h5"
    until [[ -s "$file" ]] && "$p" -c 'import h5py,sys; f=h5py.File(sys.argv[1]); sys.exit(0 if f.attrs.get("complete",False) else 1)' "$file" 2>/dev/null; do sleep 8; done
    args=(scripts/registration/recent/rsvi_physical_rows.py --sequence "$seq")
    if [[ $seq == 1 ]]; then "$p" "${args[@]}" --smoke; fi
    "$p" "${args[@]}"
    for gap in 10 20; do
        input=(--cache outputs/rsvi-physical-rows --sequence "$seq" --stride "$gap" --camera cam1)
        "$p" scripts/registration/recent/rsvi_affine_lm.py "${input[@]}" --output outputs/rsvi-physical-lm
        "$p" scripts/registration/recent/rsvi_solve.py "${input[@]}" --output outputs/rsvi-physical-solver
    done
done
