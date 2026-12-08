#!/usr/bin/env bash
set -euo pipefail
p=artifacts/modern-env/bin/python
r=scripts/registration/recent
cache=outputs/movi-learn-cache-v1
out=outputs/movi-plane-mean
mode=plane_mean_triangle
exec 9>outputs/5090-experiments.lock
flock 9
"$p" "$r/movi_learn.py" --mode "$mode" --smoke --stop-after-epoch 1 --cache outputs/movi-learn-smoke-cache --output "$out/smoke"
"$p" "$r/movi_learn.py" --mode "$mode" --smoke --cache outputs/movi-learn-smoke-cache --output "$out/smoke"
for seed in 23 47 89; do
    "$p" "$r/movi_learn.py" --mode "$mode" --seed "$seed" --cache "$cache" --output "$out/$mode-$seed"
done
selected=$("$p" - "$out" <<'PY'
from pathlib import Path
import csv,sys
runs={}
for p in Path(sys.argv[1]).glob('plane_mean_triangle-*/curve.csv'):
    rows=list(csv.DictReader(p.open()))
    if len(rows)!=30: raise ValueError(p)
    runs[p.parent.name]=min(float(r['val_epe']) for r in rows)
if len(runs)!=3: raise ValueError(runs)
print(min(runs,key=runs.get))
PY
)
"$p" "$r/movi_learn.py" --runs "$out/$mode"-* outputs/movi-triangle/triangle-89 outputs/movi-centered/centered-89 outputs/movi-learn-v1/spatial-89 --cache "$cache" --output "$out/test.csv"
for split in test control; do
    "$p" "$r/movi_transfer.py" --runs "$out/$selected" outputs/movi-triangle/triangle-89 outputs/movi-learn-v1/spatial-89 --split "$split" --output "$out/tum-$split"
done
