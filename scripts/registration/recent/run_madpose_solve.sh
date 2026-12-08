#!/usr/bin/env bash
set -euo pipefail
size=$1
split=$2
shift 2
p=artifacts/modern-env/bin/python
app=scripts/registration/recent/tum_madpose.py
pfx="$PWD/artifacts/madpose-build/sysroot/usr"
export LD_LIBRARY_PATH="$pfx/lib:$pfx/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD/artifacts/recent/madpose/source${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1
c="outputs/madpose-input-$size-$split"
for seq in $("$p" -c 'import sys; sys.path.insert(0,"scripts/registration/recent"); from tum import SPLITS; print(*SPLITS[sys.argv[1]])' "$split"); do
    while ! test -f "$c/$seq/pairs.json"; do sleep 10; done
    "$p" "$app" --cache "$c" --split "$split" --sequence "$seq" --output "outputs/madpose-$size-$split" "$@"
done
