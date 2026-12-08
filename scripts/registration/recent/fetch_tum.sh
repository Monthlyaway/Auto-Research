#!/usr/bin/env bash
set -euo pipefail
dest=data/tum-fr3
mkdir -p "$dest"
seqs=(sitting_xyz walking_rpy structure_texture_near nostructure_texture_far sitting_rpy sitting_halfsphere walking_xyz walking_halfsphere structure_texture_far structure_notexture_near cabinet long_office_household walking_static sitting_static)
for name in "${seqs[@]}"; do
    stem=rgbd_dataset_freiburg3_"$name"
    if [[ ! -f "$dest/$stem.tgz" ]]; then
        curl -fLsS --connect-timeout 25 --retry 6 --retry-all-errors -C - "https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg3/$stem.tgz" -o "$dest/$stem.tgz.part"
        gzip -t "$dest/$stem.tgz.part"
        mv "$dest/$stem.tgz.part" "$dest/$stem.tgz"
    fi
    if [[ ! -f "$dest/$stem/.ready" ]]; then
        tar -xzf "$dest/$stem.tgz" -C "$dest"
        test -f "$dest/$stem/groundtruth.txt"
        test -f "$dest/$stem/depth.txt"
        sha256sum "$dest/$stem.tgz" > "$dest/$stem/.ready"
        echo "Ready $name"
    fi
done
