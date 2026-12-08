#!/usr/bin/env bash
set -euo pipefail
p=artifacts/modern-env/bin/python
app=scripts/registration/recent/movi_learn.py
root=outputs/movi-channel-controls
exec 9>outputs/5090-experiments.lock
flock 9
for mode in flow_spatial flow_point appearance_spatial full_point; do
    "$p" "$app" --mode "$mode" --smoke --cache outputs/movi-learn-smoke-cache --output "$root/smoke/$mode"
    for seed in 23 47 89; do
        "$p" "$app" --mode "$mode" --seed "$seed" --cache outputs/movi-learn-cache-v1 --output "$root/$mode-$seed"
    done
done
flock -u 9
while ! test -f outputs/movi-learn-cache-v1/test/scenes.json; do sleep 8; done
flock 9
"$p" "$app" --runs "$root"/{flow_spatial,flow_point,appearance_spatial,full_point}-* outputs/movi-learn-v1/spatial-* --cache outputs/movi-learn-cache-v1 --output "$root/test.csv"
