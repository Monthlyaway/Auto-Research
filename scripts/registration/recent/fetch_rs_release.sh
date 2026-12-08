#!/usr/bin/env bash
# Run from the study root. Source trees and weights are ignored by Git.
set -euo pipefail
p=${RS_PYTHON:-.venv/bin/python}
work=artifacts/recent/rs-practical
rev=d8340562be6a84a879e13ae61548f96cbdf807dd
sub=a3015a3dbebe4695c188eed42609a744d0ee4768
release="$work/rolling_shutter_made_practical-$rev"
hub=checkpoints/modern/hub/checkpoints
mkdir -p "$work" "$hub"
download() {
    local url=$1 dest=$2 hash=$3
    if [[ ! -f "$dest" ]]; then
        curl -fLsS --proxy http://127.0.0.1:7897 -C - --retry 5 --retry-all-errors "$url" -o "$dest.part"
        echo "$hash  $dest.part" | sha256sum -c -
        mv "$dest.part" "$dest"
    fi
    echo "$hash  $dest" | sha256sum -c -
}
download "https://codeload.github.com/danini/rolling_shutter_made_practical/tar.gz/$rev" "$work/source.tar.gz" 4e4ef96c416070333d4c313ea85d0147e219f90a559286c0f17130daab85464c
download "https://codeload.github.com/danini/superansac/tar.gz/$sub" "$work/superansac.tar.gz" c1b7ef4b410dbb4fc9487f561d972434f99729ca185c91614e4edf72abd90ab8
if [[ ! -f "$release/external/superansac/python/pybind_rs_functions.cpp" ]]; then
    mkdir -p "$release"
    tar -xzf "$work/source.tar.gz" -C "$release" --strip-components=1
    mkdir -p "$release/external/superansac"
    tar -xzf "$work/superansac.tar.gz" -C "$release/external/superansac" --strip-components=1
    (cd "$release" && bash rs_overlay/apply_overlay.sh)
fi
download https://github.com/Parskatt/storage/releases/download/roma/roma_outdoor.pth "$hub/roma_outdoor.pth" c7a45c80d41ad788a63c641d1b686d7cb3f297f40097c6f4e75039889e5cc8ba
download https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth "$hub/dinov2_vitl14_pretrain.pth" d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428
for index in https://nexus.infra.agibot.com/repository/pypi-proxy/simple https://pypi.tuna.tsinghua.edu.cn/simple; do
    if uv pip install --python "$p" --no-deps --target artifacts/rs-roma-pkg --index-url "$index" romatch==0.1.2 loguru==0.7.3; then break; fi
done
PYTHONPATH=artifacts/rs-roma-pkg "$p" -c 'from romatch import roma_outdoor'
