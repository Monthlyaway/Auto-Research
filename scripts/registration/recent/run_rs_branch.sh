#!/usr/bin/env bash
set -euo pipefail
stage=$1
shift
p=.venv/bin/python
lock=outputs/edge-experiments.lock
if [[ $(hostname) == 5090gpu-edge-11 ]]; then
    p=artifacts/modern-env/bin/python
    lock=outputs/5090-experiments.lock
fi
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
wait_cache() {
    until [[ -s "$1" ]] && "$p" -c 'import sys,h5py; f=h5py.File(sys.argv[1]); sys.exit(0 if f.attrs.get("complete",False) else 1)' "$1" 2>/dev/null; do sleep 8; done
}
for seq in "$@"; do
    if [[ $stage == match ]]; then
        wait_cache "outputs/rsvi-roma/seq$seq/cam1/stride20/acs.h5"
        (
            exec 9>"$lock"
            flock 9
            app=scripts/registration/recent/rsvi_affine_pose.py
            if [[ $seq == 1 || $seq == 3 ]]; then "$p" "$app" --sequence "$seq" --smoke; fi
            "$p" "$app" --sequence "$seq"
        )
        continue
    fi
    for cam in cam0 cam1; do
        for stride in 10 20; do
            file="outputs/rsvi-branch/seq$seq/$cam/stride$stride/acs.h5"
            wait_cache "$file"
            if [[ $stage == transfer ]]; then
                rsync -aR -e 'ssh -F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes' "$file" Edge-04:ycy/auto-research/strong-baselines-v1/
            elif [[ $stage == solve ]]; then
                "$p" scripts/registration/recent/rsvi_solve.py --sequence "$seq" --camera "$cam" --stride "$stride" --cache outputs/rsvi-branch --output outputs/rsvi-branch-solver
            else
                exit 2
            fi
        done
    done
done
