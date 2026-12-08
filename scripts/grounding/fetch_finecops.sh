#!/usr/bin/env bash
# Pinned Figshare v1 and GQA images for external grounding controls.
set -euo pipefail
dest=data/finecops
mkdir -p "$dest"
fetch() {
    local url=$1 path=$2 bytes=$3 digest=$4
    if [[ ! -f "$path" ]]; then
        curl -fLsS --retry 6 --retry-all-errors -C - "$url" -o "$path.part"
        test "$(stat -c %s "$path.part")" -eq "$bytes"
        if [[ -n "$digest" ]]; then
            printf '%s  %s\n' "$digest" "$path.part" | md5sum -c -
        fi
        mv "$path.part" "$path"
    fi
    test "$(stat -c %s "$path")" -eq "$bytes"
    if [[ -n "$digest" ]]; then
        printf '%s  %s\n' "$digest" "$path" | md5sum -c -
    fi
}
base=https://ndownloader.figshare.com/files
fetch "$base/47136715" "$dest/test_expression_all.json" 12127597 8c61e48736bece7243ac5884b75f8b3c
fetch "$base/47091976" "$dest/expression_all_val_set.json" 8429891 18bfa8cb667106fd0e1a8bf930966ddf
fetch "$base/47092528" "$dest/expression_all_train_set.json" 74999544 eefd225e474e5a854bd567e8d8a7095b
fetch "$base/47091283" "$dest/neg_images.tgz" 567178672 2e18b8b81ca75c795a7c3395cfc7029b
fetch https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip "$dest/gqa_images.zip" 21817965542 ''
unzip -tq "$dest/gqa_images.zip"
sha256sum "$dest/gqa_images.zip" > "$dest/gqa_images.sha256"
