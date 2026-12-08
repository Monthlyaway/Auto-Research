#!/usr/bin/env bash
set -euo pipefail
for model in raft sea_half sea_native waft; do
    if [[ ! -f "outputs/ghof-$model.csv" ]]; then
        .venv/bin/python scripts/registration/recent/flow_baselines.py --model "$model" --limit 2 --output "outputs/$model-ghof-smoke.csv"
        .venv/bin/python scripts/registration/recent/flow_baselines.py --model "$model" --output "outputs/ghof-$model.csv"
    fi
done
