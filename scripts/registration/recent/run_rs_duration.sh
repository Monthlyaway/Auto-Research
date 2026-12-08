#!/usr/bin/env bash
set -euo pipefail
mode=$1
shift
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
app=scripts/registration/recent/rsvi_duration.py
root=outputs/rsvi-duration
p=.venv/bin/python
lock=outputs/edge-experiments.lock
if [[ $(hostname) == 5090gpu-edge-11 ]]; then
    p=artifacts/modern-env/bin/python
    lock=outputs/5090-experiments.lock
fi
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
is_ready() {
    [[ -s "$1" ]] && "$p" -c 'import sys,h5py; f=h5py.File(sys.argv[1]); sys.exit(0 if f.attrs.get("complete",False) else 1)' "$1" 2>/dev/null
}
for seq in "$@"; do
    until [[ -s data/tum-rsvi/dataset-seq$seq/manifest.json ]]; do sleep 10; done
    if [[ $mode == select ]]; then
        "$p" "$app" prepare --sequence "$seq"
        continue
    fi
    until [[ -s "$root/selection/seq$seq-stride20.json" ]]; do sleep 8; done
    if [[ $mode == match ]]; then
        (
            exec 9>"$lock"
            flock 9
            if [[ $seq == 1 || $seq == 3 ]]; then "$p" "$app" match --sequence "$seq" --smoke; fi
            "$p" "$app" match --sequence "$seq"
        )
        continue
    fi
    for cam in cam0 cam1; do
        for stride in 10 20; do
            cache="$root/rsvi-roma/seq$seq/$cam/stride$stride/acs.h5"
            until is_ready "$cache"; do sleep 8; done
            if [[ $mode == transfer ]]; then
                rsync -aR -e 'ssh -F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes' "$cache" Edge-04:ycy/auto-research/strong-baselines-v1/
            elif [[ $mode == evaluate ]]; then
                args=(--sequence "$seq" --camera "$cam" --stride "$stride")
                "$p" "$app" solver "${args[@]}"
                "$p" "$app" visual "${args[@]}"
                "$p" "$app" gyro "${args[@]}"
            else
                exit 2
            fi
        done
    done
done
