#!/usr/bin/env bash
# From the repo root, with the proxy exported if required.
set -euo pipefail

fetch() {
    local url=$1 dest=$2 digest=$3
    mkdir -p "$(dirname "$dest")"
    if [[ ! -f "$dest" ]]; then
        curl -fLsS --retry 4 --retry-all-errors -C - "$url" -o "$dest.part"
        printf '%s  %s\n' "$digest" "$dest.part" | sha256sum -c -
        mv "$dest.part" "$dest"
    else
        printf '%s  %s\n' "$digest" "$dest" | sha256sum -c -
    fi
}
source_tree() {
    local repo=$1 rev=$2 dest=$3 digest=$4
    local bundle="artifacts/recent/$dest/source.tgz"
    fetch "https://codeload.github.com/$repo/tar.gz/$rev" "$bundle" "$digest"
    mkdir -p "artifacts/recent/$dest/source"
    tar -xzf "$bundle" --strip-components=1 -C "artifacts/recent/$dest/source"
}
source_tree lhaippp/CamFlow-Code 2579e6ab2ae5cb0e93604630e40326a85b68be9e CamFlow-Code ea05fdc3fe8da97f34055b8b07f5bc4e1311e84787ad73c2cc33b844ba072091
source_tree lhaippp/CamFlowPlus 4e6263b3958f4c474f40eb3168a7d9785b4045c5 CamFlowPlus 180f40a7450c71a6d9c429dd2b17ed2e7221efef6caadf498cf6e6deb909ad5c
source_tree lhaippp/DMHomo dddbe4fe8722238bd1e1fb5e9f91fade175cbdd9 DMHomo ec2eaba162eed45c7327a85974dbb5d267a3de87a0304218b1d92911faf97b71
source_tree JianghaiSCU/RealSH 14e2001293132a268713cc7695148fc2c53e1faa RealSH 28d2b63be84687934201ba79b4b6b5b1253a5b93104596185c59556298a7c227
source_tree davnords/LoMa ecc947d44ddc9d50387e887bbedc743d65ffac00 LoMa bf9f43fd27bcc52776d5ac2f4654e83be71a0e21dd516ca8ec1faeb16f3a549b
source_tree Parskatt/RoMaV2 95c9968145c8906b7b59383258e9f73b02853d89 romav2 66e1539cec06a4c4a984068e82a6fb89ade5962a6f06f04475ae8fea911c0ed0

hub=checkpoints/modern/hub
dino=adc254450203739c8149213a7a69d8d905b4fcfa
fetch "https://codeload.github.com/facebookresearch/dinov3/tar.gz/$dino" artifacts/recent/dinov3.tgz bd2a6caeffc9325fa5825d925ceebaee09dd6554a29618204fbeeabc75101307
mkdir -p "$hub/facebookresearch_dinov3_$dino"
tar -xzf artifacts/recent/dinov3.tgz --strip-components=1 -C "$hub/facebookresearch_dinov3_$dino"
fetch https://github.com/Parskatt/dad/releases/download/v0.1.0/dad.pth "$hub/checkpoints/dad.pth" 7d827844649faf5213ba97e7adb43e16b936dd3d11ab2d0fc0d602c67fae781f
fetch https://github.com/davnords/storage/releases/download/loma/loma_B.pt "$hub/checkpoints/loma_B.pt" 3a38824391e22b33bb3e10377c7736243fd8a2fbf1561446e7e133e497c35758
fetch https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth "$hub/checkpoints/dinov2_vitl14_pretrain.pth" d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428
fetch https://github.com/Parskatt/RoMaV2/releases/download/v2.0.1/romav2.0.1.pt "$hub/checkpoints/romav2.0.1.pt" 1557dec0d21b62366465f7ff4d5fdf228cc695d0582e196ad2b80e05230828b7
fetch 'https://drive.usercontent.google.com/download?id=1U_GmwFZBzV-mmFOj8BlWOwoxVD3lxaUq&export=download&confirm=t' data/modern/realsh/checkpoint.pth 61cba46c775e4f7b32f2f1b07e1a1085ea56cc25fc2f3c1e2d7c3f68a40398e9

source_tree princeton-vl/SEA-RAFT 9137517ba24e628442aec097d3afe71d03503b75 SEA-RAFT 0b7dcbe96dabe42b6e82dc0c688a8620b7f1775766c3de3e38fe8f0e61b29d6c
source_tree princeton-vl/WAFT b152ff1cad1af8c185ee7b141997c48ff3334c87 WAFT 2df06902db7bbf3383a6af4cba40a6b3cfd029d004f713c6575fb87276fba5bc
fetch 'https://huggingface.co/MemorySlices/Tartan-C-T-TSKH-spring540x960-M/resolve/eb97ef34ba5d856c3fa2cdcd073150c057ac8b69/model.safetensors?download=true' checkpoints/sea-raft/spring-M.safetensors cb8cfbf14c5e0f6734b64add383708b7ff68cc6089a0007c67165d4761346102
fetch 'https://drive.usercontent.google.com/download?id=1CxzBQx0iSg6AyIgt6MF0ROlF_cAeZLPC&export=download&confirm=t' checkpoints/waft/tar-c-t.pth 9f4b24f48b3937eca690a12b73bc3190effde6d4d4c87db01998fe63d846397f
