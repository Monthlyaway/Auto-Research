#!/usr/bin/env bash
set -euo pipefail
for partition in images geometry flow; do
    while ! test -f "data/sintel/$partition/manifest.json"; do sleep 8; done
done
while systemctl --user is-active --quiet autoresearch-sintel-geometry-v1; do sleep 8; done
.venv/bin/python - <<'PY'
from pathlib import Path
import pandas as pd
frames = [pd.read_csv(p) for p in Path("outputs/sintel-geometry-audit").glob("*.csv") if not p.name.endswith(".partial.csv")]
if len(frames) != 23:
    raise ValueError("Missing Sintel camera audit")
d = pd.concat(frames)
pivot = d.pivot(index=["sequence","frame"],columns="convention",values="within_1")
if len(pivot) != 1041 or not pivot.notna().all().all():
    raise ValueError("Incomplete Sintel camera audit")
print("Mean per-sequence fractions within 1px", pivot.groupby(level="sequence").mean().mean().to_dict(), flush=True)
PY
exec 9>outputs/edge-experiments.lock
flock 9
for family in blend camflow da3; do
    .venv/bin/python scripts/registration/recent/sintel_evaluate.py --model "$family" --depth z --smoke --output "outputs/sintel-$family-smoke"
    .venv/bin/python scripts/registration/recent/sintel_evaluate.py --model "$family" --depth z --output "outputs/sintel-$family-full"
done
