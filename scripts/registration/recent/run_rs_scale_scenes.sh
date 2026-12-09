#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
build=artifacts/rsvi-synthetic
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu:$PWD/$build/release"
out=outputs/rsvi-synthetic-scale
export RSVI_SCENE_DIR="$PWD/$out/scenes"
mkdir -p "$out/ac_rs_7direct"
sha256sum --quiet -c "$build/manifest.sha256"
for trial in {50..149}; do
    dst="$out/ac_rs_7direct/$trial.csv"
    if [[ -s $dst ]]; then continue; fi
    RSVI_TRIAL_OFFSET="$trial" "$build/benchmark" --method ac_rs_7direct --trials 1 > "$dst.partial"
    .venv/bin/python - "$dst.partial" "$trial" <<'PY'
import csv,sys
with open(sys.argv[1]) as f: rows=list(csv.DictReader(f))
assert len(rows)==31 and all(int(r["trial"])==int(sys.argv[2]) and r["method"]=="ac_rs_7direct" for r in rows)
assert sum(r["experiment"]=="increasing_rs" for r in rows)==6
PY
    mv "$dst.partial" "$dst"
done
