#!/usr/bin/env bash
set -euo pipefail
r=scripts/registration/recent
python_bin=${PYTHON_BIN:-artifacts/modern-env/bin/python}
cache=outputs/ghof-tracks-camflow-v1
root=outputs/ghof-learn-v1
mkdir -p "$root"
exec 9>outputs/5090-experiments.lock
flock 9
"$python_bin" "$r/track_data.py" --output "$cache"
runs=()
for seed in 23 47 89; do
    run="$root/point-$seed"
    "$python_bin" "$r/learn_tracks.py" --cache "$cache" --mode point --seed "$seed" --output "$run"
    runs+=("$run")
done
run="$root/strength-23"
"$python_bin" "$r/learn_tracks.py" --cache "$cache" --mode strength --seed 23 --output "$run"
"$python_bin" "$r/eval_weights.py" --runs "${runs[@]}" "$run" --output "$root/heldout.csv"
