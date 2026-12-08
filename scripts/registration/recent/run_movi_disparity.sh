#!/usr/bin/env bash
set -euo pipefail
p=.venv/bin/python
r=scripts/registration/recent
cache=outputs/movi-disparity-v1
out=outputs/movi-disparity-models
export PYTHONPATH="$PWD/artifacts/movi-geometry-deps${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1
exec 9>outputs/edge-experiments.lock
flock 9
"$p" - "$cache" <<'PY'
from pathlib import Path
import sys
import pandas as pd
root=Path(sys.argv[1])
if not (root/"validation/scenes.json").is_file():
    raise ValueError("Missing validation cache manifest")
fs=sorted((root/"validation-oracle").glob("*.csv"))
d=pd.concat(pd.read_csv(f) for f in fs)
p=d.query('subset=="all"').pivot(index="scene",columns="method",values="epe")
if len(p)!=250 or p.isna().any().any() or not (p.disparity_triangle.mean()<p.dense_plane_segment.mean()):
    raise ValueError("No measured benefit for the new vertex on all validation scenes")
print("Validation oracle before training",p.mean().to_dict(),flush=True)
PY
"$p" "$r/movi_learn.py" --mode triangle --smoke --stop-after-epoch 1 --cache outputs/movi-disparity-smoke --output "$out/smoke"
"$p" "$r/movi_learn.py" --mode triangle --smoke --cache outputs/movi-disparity-smoke --output "$out/smoke"
"$p" "$r/movi_disparity_cache.py" --split train --output "$cache"
for seed in 23 47 89; do
    "$p" "$r/movi_learn.py" --mode triangle --seed "$seed" --cache "$cache" --output "$out/disparity-$seed"
done
selected=$("$p" - "$out" <<'PY'
import csv,sys
from pathlib import Path
values={}
for f in Path(sys.argv[1]).glob("disparity-*/curve.csv"):
    c=list(csv.DictReader(f.open()))
    if len(c)!=30: raise ValueError(f)
    values[f.parent.name]=min(float(r["val_epe"]) for r in c)
if len(values)!=3: raise ValueError(values)
print(min(values,key=values.get))
PY
)
printf '%s\n' "$selected" > "$out/selected.txt"
"$p" "$r/movi_disparity_transfer.py" --split dev --smoke --run "$out/$selected" --output "$out/tum-smoke"
for split in test control; do
    "$p" "$r/movi_disparity_transfer.py" --split "$split" --run "$out/$selected" --output "$out/tum-$split"
done
"$p" "$r/movi_disparity_cache.py" --split test --output "$cache"
"$p" "$r/movi_learn.py" --cache "$cache" --runs "$out"/disparity-* --output "$out/test.csv"
