#!/usr/bin/env bash
set -euo pipefail
p=artifacts/modern-env/bin/python
app=scripts/registration/recent/movi_transfer.py
runs=(outputs/movi-triangle/triangle-89 outputs/movi-centered/centered-89 outputs/movi-channel-controls/flow_spatial-47 outputs/movi-learn-v1/spatial-89)
exec 9>outputs/5090-experiments.lock
flock 9
"$p" "$app" --runs "${runs[@]}" --split dev --smoke --output outputs/movi-variants-tum-smoke
for s in test control; do
    "$p" "$app" --runs "${runs[@]}" --split "$s" --output "outputs/movi-variants-tum-$s"
done
