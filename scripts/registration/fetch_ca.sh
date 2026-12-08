#!/usr/bin/env bash
set -euo pipefail
mkdir -p data/ca artifacts/upstream checkpoints/hub/checkpoints checkpoints/homogan checkpoints/depth-anything-v2-small
fetch_ca() {
    local url=$1 dest=$2 checksum=$3
    if [[ ! -s "$dest" ]]; then
        curl -fLsS --retry 3 --retry-all-errors "$url" -o "$dest.part"
        mv "$dest.part" "$dest"
    fi
    printf '%s  %s\n' "$checksum" "$dest" | sha256sum -c -
}
fetch_ca 'https://drive.usercontent.google.com/download?id=19d2ylBUPcMQBb_MNBBGl9rCAS7SU-oGm&export=download&confirm=t' data/CA-Unsupervised.zip 56a9bf489d4860e22980f7f55283077fe86d5f90b0b23264e7985323c9f50edd
fetch_ca 'https://raw.githubusercontent.com/JirongZhang/DeepHomography/3e811b7d06f84de34eae056baaf90ca886ae3908/Data/Coordinate-v2/Coordinate-v2.zip' data/ca_coords_v2.zip 191c632080471e2bcfa38625b92831482c400362bff2c873b04666b979e32d53
unzip -oq data/CA-Unsupervised.zip '*/Data/Test/*.mp4' '*/Data/Coordinate/*.npy' -d data/ca
unzip -oq data/ca_coords_v2.zip -d data/ca
fetch_ca 'https://codeload.github.com/megvii-research/HomoGAN/tar.gz/9edc815e7928e626ab15279fb0f492a6876fc3ed' artifacts/upstream/homogan.tgz d432fbc6a4b5dd74866ed6e943938d3c1cd4f9f6173f92ac465eff2a504ca5c4
mkdir -p artifacts/upstream/homogan
tar -xzf artifacts/upstream/homogan.tgz -C artifacts/upstream/homogan --strip-components=1
fetch_ca 'https://drive.usercontent.google.com/download?id=1U-ZvVNMWO2yfZLwmkS6wva0Xi7R2UKpL&export=download&confirm=t' checkpoints/homogan/finetuned.ckpt ce853e60505283a85cc21c0b92779c11847948292de2f4ef8ea87af468acc6e3
fetch_ca 'https://download.pytorch.org/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth' checkpoints/hub/checkpoints/raft_large_C_T_SKHT_V2-ff5fadd5.pth ff5fadd56d26b40647388883af1547351ea17868b765c05b27231e72dd16a322
url=https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/resolve/5426e4f0f36572d16453bbda7a8389317b1bef99
path=checkpoints/depth-anything-v2-small
fetch_ca "$url/config.json" "$path/config.json" c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75
fetch_ca "$url/preprocessor_config.json" "$path/preprocessor_config.json" d41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84
fetch_ca "$url/model.safetensors" "$path/model.safetensors" 3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70
