#!/usr/bin/env bash
set -euo pipefail
p=.venv/bin/python
r=scripts/registration/recent/flow_transfer.py
for dataset in davis ca; do
    suffix=.csv
    if [[ $dataset == ca ]]; then suffix=; fi
    "$p" "$r" --dataset "$dataset" --model sea_native --limit 2 --output "outputs/$dataset-sea-smoke$suffix"
    "$p" "$r" --dataset "$dataset" --model sea_native --output "outputs/$dataset-sea-confirm$suffix"
done
