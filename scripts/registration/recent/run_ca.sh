#!/usr/bin/env bash
set -euo pipefail
for model in camflow dmhomo realsh; do
  output="outputs/ca-${model}.csv"
  if [[ -f "$output" ]] && [[ "$(wc -l < "$output")" == 4201 ]]; then
    continue
  fi
  .venv/bin/python scripts/registration/recent/camera.py --model "$model" --dataset ca --output "$output"
done
