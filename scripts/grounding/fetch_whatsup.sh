#!/usr/bin/env bash
set -euo pipefail
dest=data/whatsup
mkdir -p "$dest"
fetch() {
    local name=$1 url=$2 digest=$3
    if [[ ! -f "$dest/$name" ]]; then
        curl -fLsS --retry 8 --retry-all-errors -C - "$url" -o "$dest/$name.part"
        echo "$digest  $dest/$name.part" | sha256sum -c -
        mv "$dest/$name.part" "$dest/$name"
    else
        echo "$digest  $dest/$name" | sha256sum -c -
    fi
}
fetch A.parquet https://huggingface.co/datasets/amitakamath2/whatsup/resolve/6b031aa79f1b104a5af284bbca5cac4bbc04b7c1/data/train-00000-of-00001.parquet e1559335175aeda746bff788313032a0cd56f317be6fc8803ca6f32ec1652604
fetch B.parquet https://huggingface.co/datasets/ServiceNow/whatsup_controlled_images_b_inference_test/resolve/8bcd7939eaf30d064eec6ca49ea95677957092fc/data/Controlled_Images_B-00000-of-00001.parquet 95dc3713f0dd083b0783bdbd1508355cd68ff3694bf60237b5263f4d45007e9f
