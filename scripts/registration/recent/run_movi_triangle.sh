#!/usr/bin/env bash
set -euo pipefail
p=artifacts/modern-env/bin/python
app=scripts/registration/recent/movi_learn.py
out=outputs/movi-triangle
cache=outputs/movi-learn-cache-v1
exec 9>outputs/5090-experiments.lock
flock 9
for mode in triangle triangle_scalar; do
    "$p" "$app" --mode "$mode" --smoke --stop-after-epoch 1 --cache outputs/movi-learn-smoke-cache --output "$out/smoke/$mode"
    "$p" "$app" --mode "$mode" --smoke --cache outputs/movi-learn-smoke-cache --output "$out/smoke/$mode"
done
for seed in 23 47 89; do
    "$p" "$app" --mode triangle --seed "$seed" --cache "$cache" --output "$out/triangle-$seed"
done
"$p" "$app" --mode triangle_scalar --cache "$cache" --output "$out/triangle_scalar-23"
flock -u 9
while ! test -f "$cache/test/scenes.json"; do sleep 8; done
flock 9
"$p" "$app" --runs "$out"/triangle-* "$out/triangle_scalar-23" outputs/movi-learn-v1/spatial-* --cache "$cache" --output "$out/test.csv"
