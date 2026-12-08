#!/usr/bin/env bash
set -euo pipefail
r=scripts/registration/recent
p=artifacts/modern-env/bin/python
cache=outputs/movi-learn-cache-v1
out=outputs/movi-centered
exec 9>outputs/5090-experiments.lock
flock 9
"$p" "$r/movi_learn.py" --mode centered --smoke --cache outputs/movi-learn-smoke-cache --output "$out/smoke"
for seed in 23 47 89; do
    "$p" "$r/movi_learn.py" --mode centered --seed "$seed" --cache "$cache" --output "$out/centered-$seed"
done
"$p" "$r/movi_learn.py" --runs "$out"/centered-* outputs/movi-learn-v1/spatial-* --cache "$cache" --output "$out/test.csv"
flock -u 9
selected=$("$p" - <<'PY'
import csv
from pathlib import Path
root=Path('outputs/movi-centered')
curves={p.parent.name:list(csv.DictReader(p.open())) for p in root.glob('centered-*/curve.csv')}
if set(curves)!={'centered-23','centered-47','centered-89'} or any(len(s)!=30 for s in curves.values()):
    raise ValueError('Incomplete runs')
print(min(curves, key=lambda k:min(float(row['val_epe']) for row in curves[k])))
PY
)
runs=(outputs/movi-learn-v1/spatial-89 "$out/$selected")
"$p" "$r/movi_reframe.py" --mode cached --runs "${runs[@]}" --output outputs/movi-reframe-centered-val
flock 9
"$p" "$r/movi_reframe.py" --mode rgb --device cuda --smoke --runs "${runs[@]}" --output outputs/movi-reframe-gpu-smoke
"$p" "$r/movi_reframe.py" --mode rgb --device cuda --runs "${runs[@]}" --output outputs/movi-reframe-rgb-val
flock -u 9
