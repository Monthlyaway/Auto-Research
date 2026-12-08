#!/usr/bin/env bash
# Run on Edge-04 after the parent has copied the verified archives.
set -euo pipefail
app=scripts/registration/recent/tum.py
for name in sitting_rpy sitting_halfsphere walking_xyz walking_halfsphere structure_texture_far structure_notexture_near cabinet long_office_household walking_static sitting_static; do
    folder=data/tum-fr3/rgbd_dataset_freiburg3_"$name"
    if [[ ! -f "$folder/.ready" ]]; then
        sha256sum -c "$folder.tgz.sha256"
        tar -xzf "$folder.tgz" -C data/tum-fr3
        test -f "$folder/groundtruth.txt"
        cp "$folder.tgz.sha256" "$folder/.ready"
    fi
done
exec 9>outputs/edge-experiments.lock
flock 9
for split in test control; do
    for model in sea_native camflow; do
        .venv/bin/python "$app" --model "$model" --split "$split" --output "outputs/tum-$model-$split"
    done
done
