#!/usr/bin/env bash
set -euo pipefail
p=.venv/bin/python
app=scripts/registration/recent/movi_camflow_train.py
root=outputs/movi-camflow-matched
exec 9>outputs/edge-experiments.lock
for split in train validation; do
    while ! test -f "outputs/movi-gray/$split/fingerprints.json" || ! test -f "outputs/movi-learn-cache-v1/$split/fingerprints.json"; do sleep 8; done
done
flock 9
"$p" "$app" --smoke --stop-after 1 --output "$root-smoke"
"$p" "$app" --smoke --output "$root-smoke"
"$p" "$app" --output "$root"
flock -u 9
while ! test -f outputs/movi-gray/test/fingerprints.json || ! test -f outputs/movi-cpu-cache/test/fingerprints.json; do sleep 8; done
flock 9
"$p" "$app" --test --labels outputs/movi-cpu-cache --output "$root"
