#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
family=$1
case $family in
    roma|branch|loma) base=outputs ;;
    duration) base=outputs/rsvi-duration ;;
    *) exit 2 ;;
esac
cache="$base/rsvi-$family"
[[ $family != duration ]] || cache="$base/rsvi-roma"
output="$base/rsvi-$family-affine-lm"
scores=(MAGSAC)
[[ $family != roma ]] || scores+=(MSAC)
for score in "${scores[@]}"; do
    for seq in {1..10}; do
        for cam in cam1 cam0; do
            for gap in 10 20; do
                file="$cache/seq$seq/$cam/stride$gap/acs.h5"
                until [[ -s "$file" ]] && .venv/bin/python -c 'import sys,h5py; f=h5py.File(sys.argv[1]); sys.exit(0 if f.attrs.get("complete",False) else 1)' "$file" 2>/dev/null; do sleep 8; done
                cmd=(.venv/bin/python scripts/registration/recent/rsvi_affine_lm.py --cache "$cache" --output "$output" --sequence "$seq" --camera "$cam" --stride "$gap" --scoring "$score")
                if [[ $seq/$cam/$gap == 1/cam1/10 ]]; then "${cmd[@]}" --smoke; fi
                "${cmd[@]}"
            done
        done
    done
done
