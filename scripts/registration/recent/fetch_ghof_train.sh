#!/usr/bin/env bash
set -euo pipefail
dir=data/modern/ghof_train
mkdir -p "$dir"
dest="$dir/GHOF-Trainset.zip"
if [[ ! -f "$dest" ]]; then
    curl -fLsS -C - --retry 6 --retry-all-errors \
        'https://drive.usercontent.google.com/download?id=1duHQBIWLOPHd5LxBBLpsy6-3FAg_kqNp&export=download&confirm=t' -o "$dest.part"
    test "$(stat -c %s "$dest.part")" = 10341245756
    unzip -tq "$dest.part"
    mv "$dest.part" "$dest"
fi
sha256sum "$dest" > "$dir/archive.sha256"
