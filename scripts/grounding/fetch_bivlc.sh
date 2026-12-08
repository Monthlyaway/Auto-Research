#!/usr/bin/env bash
set -euo pipefail
dir=data/bivlc
mkdir -p "$dir"
rev=618ad54047c6bc3807226ce15de6b5ca027c4255
base="https://huggingface.co/datasets/imirandam/BiVLC/resolve/$rev/data"
digests=(664a1c3e6a76af239ccaec06c8b9bc137c6582f3ff9bb7bd14f728814d940a10 b7de5c244dbdae3e230ee64173cedfacb5c0667aeab5bf12993af08fa71bc063)
for i in 0 1; do
    name="test-0000$i-of-00002.parquet"
    if [[ ! -f "$dir/$name" ]]; then
        curl -fLsS --retry 6 --retry-all-errors -C - "$base/$name" -o "$dir/$name.part"
        echo "${digests[i]}  $dir/$name.part" | sha256sum -c -
        mv "$dir/$name.part" "$dir/$name"
    else
        echo "${digests[i]}  $dir/$name" | sha256sum -c -
    fi
done
