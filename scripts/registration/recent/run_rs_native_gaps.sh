#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
stage=$1
shift
p=.venv/bin/python
app=scripts/registration/recent/rsvi_gap_matches.py
for seq in "$@"; do
    case "$stage" in
        match)
            "$p" "$app" select --sequence "$seq"
            (
                exec 9>outputs/edge-experiments.lock
                flock 9
                if [[ $seq == 1 ]]; then "$p" "$app" match --sequence 1 --smoke; fi
                "$p" "$app" match --sequence "$seq"
            )
            ;;
        solve)
            until [[ -s outputs/rsvi-native-gaps/seq$seq/match.complete ]]; do sleep 8; done
            if [[ $seq == 1 ]]; then "$p" scripts/registration/recent/rsvi_gap_pose.py --sequence 1 --smoke; fi
            "$p" scripts/registration/recent/rsvi_gap_pose.py --sequence "$seq"
            ;;
        *) exit 2 ;;
    esac
done
