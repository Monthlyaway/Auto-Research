#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for sensor in tango_bottom c2; do
    until [[ -s data/penncosyvio/$sensor/manifest.json ]]; do sleep 15; done
    for seq in as af bs bf; do
        if [[ ! -f outputs/penn-frames/$sensor/$seq/complete ]]; then
            .venv/bin/python scripts/registration/recent/penn_prepare.py "$sensor" "$seq"
        fi
    done
done
