#!/usr/bin/env bash
set -euo pipefail
p=artifacts/modern-env/bin/python
r=scripts/registration/recent
root=outputs/movi-learn-v1
cache=outputs/movi-learn-cache-v1
mkdir -p "$root"
for split in train validation; do
    while ! test -f "$cache/$split/scenes.json"; do sleep 8; done
done
exec 9>outputs/5090-experiments.lock
flock 9
for seed in 23 47 89; do
    "$p" "$r/movi_learn.py" --seed "$seed" --cache "$cache" --output "$root/spatial-$seed"
done
"$p" "$r/movi_learn.py" --mode scalar --seed 23 --cache "$cache" --output "$root/scalar-23"
flock -u 9
while ! test -f data/movi_e/256x256/1.0.0/test-manifest.json; do sleep 8; done
flock 9
"$p" "$r/movi_learn_cache.py" --split test --output "$cache"
"$p" "$r/movi_learn.py" --runs "$root"/spatial-* "$root/scalar-23" --cache "$cache" --output "$root/test.csv"
