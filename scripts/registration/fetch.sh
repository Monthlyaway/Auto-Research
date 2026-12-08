#!/usr/bin/env bash
# Run from the repository root.
set -euo pipefail
downloads=artifacts/upstream
weights=checkpoints/hub/checkpoints
mkdir -p "$downloads" "$weights" data/hpatches

fetch() {
    local url=$1 dest=$2 checksum=$3
    if [[ ! -s "$dest" ]]; then
        curl -fLsS --retry 3 --retry-all-errors "$url" -o "$dest.part"
        mv "$dest.part" "$dest"
    fi
    printf '%s  %s\n' "$checksum" "$dest" | sha256sum -c -
}

fetch https://codeload.github.com/cvg/LightGlue/tar.gz/5a650c444718caffc2669dc0094cde908f42dd73 "$downloads/lightglue.tgz" d46a078201a3d285af4b72d898b6720a4984c56091c5d79b536c28e1407d6fe4
fetch https://codeload.github.com/verlab/accelerated_features/tar.gz/e92685f57f8318b18725c5c8c0bd28c7fe188d9a "$downloads/xfeat.tgz" 2a567feda3bf4ed2a919f96a8bb07013b778bad207bb2693d0a65b121b074a36
for model in lightglue xfeat; do
    mkdir -p "$downloads/$model"
    tar -xzf "$downloads/$model.tgz" -C "$downloads/$model" --strip-components=1
done
release=https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv
fetch "$release/superpoint_v1.pth" "$weights/superpoint_v1.pth" 52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e
fetch "$release/superpoint_lightglue.pth" "$weights/superpoint_lightglue_v0-1_arxiv.pth" 6ff7040d0a497fc6639337946d7538dae07428c18f77a067a0b5a960e7cc551a
fetch 'https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/hpatches-sequences-release.zip?download=true' data/hpatches/sequences.zip 99cf7e1ca167896eb4ca2fe3d903beff6566243a3c0c8e07a13a2596648ad670
unzip -oq data/hpatches/sequences.zip -d data/hpatches
