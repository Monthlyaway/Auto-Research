#!/usr/bin/env bash
set -euo pipefail
python_bin=${FLOW_PYTHON:-.venv/bin/python}
for model in raft sea_half sea_native waft; do
    if [[ ! -f "outputs/ghof-$model.csv" ]]; then
        "$python_bin" scripts/registration/recent/flow_baselines.py --model "$model" --limit 2 --output "outputs/$model-ghof-smoke.csv"
        "$python_bin" scripts/registration/recent/flow_baselines.py --model "$model" --output "outputs/ghof-$model.csv"
    fi
done
