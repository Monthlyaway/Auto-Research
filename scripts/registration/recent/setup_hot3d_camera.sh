#!/usr/bin/env bash
set -euo pipefail
rev=1aed9608616f62b6468c9c1a1042d60e9c210c70
base=https://raw.githubusercontent.com/facebookresearch/hand_tracking_toolkit/$rev/hand_tracking_toolkit
dst=artifacts/hot3d-camera/hand_tracking_toolkit
mkdir -p "$dst"
for file in camera_distortion.py math_utils.py; do
    if [[ ! -s $dst/$file ]]; then
        curl -fLsS --proxy http://127.0.0.1:7897 --retry 4 "$base/$file" -o "$dst/$file.part"
        mv "$dst/$file.part" "$dst/$file"
    fi
done
(cd "$dst" && sha256sum --quiet -c - <<'HASH'
83815230ee4401c1e45208149263f1606164452e710e0090179b18d2ef5cd047  camera_distortion.py
1209672b2c59e57f9cd2a8a3252637cf39e65bbd5fcabbe7e47beee635a362c9  math_utils.py
HASH
)
