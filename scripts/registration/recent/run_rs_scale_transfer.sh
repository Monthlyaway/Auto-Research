#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
# Some match archives were produced on the peer and copied without dataset links.
if [[ $1 == tum ]]; then
    PYTHONPATH="$PYTHONPATH:$PWD/scripts/registration/recent" .venv/bin/python - <<'PYTHON'
from pathlib import Path
from rsvi_roma import setup_view
for camera in ("cam1", "cam0"):
    for sequence in range(3, 11):
        setup_view(Path("data/tum-rsvi"), Path("outputs/rsvi-romav2/views")/camera, camera, sequence)
PYTHON
fi
p=(.venv/bin/python scripts/registration/recent/rsvi_scale_transfer.py "$1")
"${p[@]}" --smoke --output outputs/rsvi-scale-real-smoke
"${p[@]}"
