#!/usr/bin/env bash
set -euo pipefail
src=artifacts/recent/MonST3R
dst=checkpoints/monst3r
mkdir -p "$src/source" "$dst"
source_rev=574cc77ad278bad582f470e5382624e01f8769a7
croco_rev=bd6f4e07d5c4f13ae5388efc052dadf142aff754
model_rev=1ea2a9eade23a10898ec73be3fd44b5aa4ea0255
get() {
    local url=$1 path=$2
    if [[ ! -f "$path" ]]; then
        curl -fLsS --retry 7 --retry-all-errors -C - "$url" -o "$path.part"
        mv "$path.part" "$path"
    fi
}
get "https://codeload.github.com/Junyi42/monst3r/tar.gz/$source_rev" "$src/source.tgz"
tar -xzf "$src/source.tgz" --strip-components=1 -C "$src/source"
get "https://codeload.github.com/Junyi42/croco/tar.gz/$croco_rev" "$src/croco.tgz"
mkdir -p "$src/source/croco"
tar -xzf "$src/croco.tgz" --strip-components=1 -C "$src/source/croco"
base="https://huggingface.co/Junyi42/MonST3R_PO-TA-S-W_ViTLarge_BaseDecoder_512_dpt/resolve/$model_rev"
get "$base/config.json" "$dst/config.json"
get "$base/model.safetensors" "$dst/model.safetensors"
echo "53089f3bf16ef8d546d9c00232474f2b42490ce359986a1795795c6dc07a3e57  $dst/model.safetensors" | sha256sum -c -
sha256sum "$src/source.tgz" "$src/croco.tgz" "$dst/config.json"
