#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=.venv/bin/python
app=scripts/registration/recent/rsvi_solve.py
args=(--sequence 1 --camera cam0 --stride 10)
"$p" "$app" "${args[@]}" --smoke
for score in MSAC MAGSAC; do
  for seq in {1..10}; do
    for cam in cam0 cam1; do
      for stride in 10 20; do
        path="outputs/rsvi-roma/seq$seq/$cam/stride$stride/acs.h5"
        until "$p" -c 'import h5py,sys; f=h5py.File(sys.argv[1]); sys.exit(0 if f.attrs["complete"] else 1)' "$path" 2>/dev/null; do sleep 8; done
        "$p" "$app" --sequence "$seq" --camera "$cam" --stride "$stride" --scoring "$score"
      done
    done
  done
done
