#!/usr/bin/env bash
set -euo pipefail
# Export https_proxy before invoking on the two research nodes.
fetch() {
    local url=$1 path=$2 sha=$3
    mkdir -p "$(dirname "$path")"
    if [[ ! -f "$path" ]]; then
        curl -fLsS --retry 6 --retry-all-errors -C - "$url" -o "$path.part"
        printf '%s  %s\n' "$sha" "$path.part" | sha256sum -c -
        mv "$path.part" "$path"
    else
        printf '%s  %s\n' "$sha" "$path" | sha256sum -c -
    fi
}
root=artifacts/recent/GyroFlowPlus
fetch 'https://drive.usercontent.google.com/download?id=1X-wAH0GZyHFukuBkmSWNBDlldopUIHGC&export=download&confirm=t' data/modern/ghof_final/GHOF_Final_20230705.npy e5ecb50e024cf10114cdfb95b875fa8c713c5bcb6dfb289e86e7e2bad5dd083e
fetch 'https://drive.usercontent.google.com/download?id=1Bv9TTHw_m8CWNTOpg9TP5IuQPqdNXR-B&export=download&confirm=t' checkpoints/gyroflowplus/step_418600_homo.pth d5a85d4440dd40db91762607940e610c0edc1f0a5c0adebaabad5f59ecb368fa
fetch 'https://codeload.github.com/lhaippp/GyroFlowPlus/tar.gz/f2c9fab07272a7717a6576e0bde0a0cc3e672ea2' "$root/source.tgz" 98465b87567024a7da840eef8b021113737449bd74069de09eb12a14273e4b16
mkdir -p "$root/source"
tar -xzf "$root/source.tgz" --strip-components=1 -C "$root/source"
