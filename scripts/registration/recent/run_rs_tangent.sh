#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
family=$1
shift
base=outputs/rsvi-$family
solvers=$base-solver
# Use exactly the same starting pose as the archived physical fit; only its
# branch-corrected RoMa Jacobians are read from the controlled replay cache.
if [[ $family == branch ]]; then solvers=outputs/rsvi-solver; fi
for seq in "$@"; do
    for gap in 10 20; do
        path=$base/seq$seq/cam1/stride$gap/acs.h5
        until [[ -s "$path" && -s "$solvers/seq$seq/cam1/stride$gap/MSAC/099-ac_rs_7direct.json" ]] && .venv/bin/python -c 'import sys,h5py; h=h5py.File(sys.argv[1]); sys.exit(0 if h.attrs.get("complete",False) else 1)' "$path" 2>/dev/null; do sleep 8; done
    done
    app=(.venv/bin/python scripts/registration/recent/rsvi_affine_tangent.py --sequence "$seq" --cache "$base" --solvers "$solvers")
    dst=outputs/rsvi-tangent-$family
    if [[ $seq == 1 ]]; then "${app[@]}" --smoke --output "$dst-smoke"; fi
    "${app[@]}" --output "$dst"
done
