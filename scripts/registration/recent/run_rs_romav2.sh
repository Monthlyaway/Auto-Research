#!/usr/bin/env bash
set -euo pipefail
mode=$1
shift
p=.venv/bin/python
if [[ $(hostname) == 5090gpu-edge-11 ]]; then p=artifacts/modern-env/bin/python; fi
"$p" -c 'import h5py'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cache=outputs/rsvi-romav2
for seq in "$@"; do
    if [[ $mode == match ]]; then
        until [[ -s data/tum-rsvi/dataset-seq$seq/publisher-md5.txt ]]; do sleep 8; done
        (
            exec 9>outputs/edge-experiments.lock
            flock 9
            app=scripts/registration/recent/rsvi_romav2.py
            if [[ $seq == 3 ]]; then "$p" "$app" --smoke --sequence "$seq"; fi
            "$p" "$app" --sequence "$seq"
        )
        continue
    fi
    for cam in cam1 cam0; do
        for gap in 10 20; do
            file="$cache/seq$seq/$cam/stride$gap/acs.h5"
            until [[ -s "$file" ]] && "$p" -c 'import h5py,sys; f=h5py.File(sys.argv[1]); sys.exit(0 if f.attrs.get("complete",False) else 1)' "$file" 2>/dev/null; do sleep 8; done
            if [[ $mode == transfer ]]; then
                rsync -aR -e 'ssh -F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes' "$file" Edge-04:ycy/auto-research/strong-baselines-v1/
            elif [[ $mode == evaluate ]]; then
                flags=(--cache "$cache" --sequence "$seq" --stride "$gap" --camera "$cam")
                "$p" scripts/registration/recent/rsvi_solve.py "${flags[@]}" --output outputs/rsvi-romav2-solver
                "$p" scripts/registration/recent/rsvi_affine_lm.py "${flags[@]}" --output outputs/rsvi-romav2-affine-lm
            else
                exit 2
            fi
        done
    done
    if [[ $mode == evaluate ]]; then
        "$p" scripts/registration/recent/rsvi_two_frame.py --sequence "$seq" --cache "$cache" --solvers outputs/rsvi-romav2-solver --output outputs/rsvi-fit-romav2
    fi
done
