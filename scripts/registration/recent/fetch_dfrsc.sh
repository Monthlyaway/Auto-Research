#!/usr/bin/env bash
set -euo pipefail
root=artifacts/recent/DFRSC
mkdir -p "$root/source" checkpoints/dfrsc
get() {
  local url=$1 file=$2 sha=$3
  if [[ ! -f "$file" ]]; then
    curl -fLsS --proxy http://127.0.0.1:7897 --retry 5 --retry-all-errors -C - "$url" -o "$file.part"
    echo "$sha  $file.part" | sha256sum -c -
    mv "$file.part" "$file"
  fi
  echo "$sha  $file" | sha256sum -c -
}
get https://codeload.github.com/ljzycmd/DFRSC/tar.gz/adde28a1e7e9b287d451dba7402fff2005d94315 "$root/source.tgz" 14bc0aec7b618cf1c9417fcd795176fc60435d3c4955cc631fd67eb2a23330f1
tar -xzf "$root/source.tgz" --strip-components=1 -C "$root/source"
get https://github.com/ljzycmd/DFRSC/releases/download/ckpts/dfrsc_3f_bsrsc.pth checkpoints/dfrsc/bsrsc-3f.pth bfadc5aeab50362dac4da4200be8eaf31f2911364f30862616949a3eb0c720fc
src="$root/source/model/dfrsc.py"
# Only BasicSR's architecture registry decorator is used in this source file.
# Direct construction uses the same forward and state_dict without importing the
# training/evaluation framework or its legacy torchvision dependencies.
test "$(grep -c '^@ARCH_REGISTRY.register()' "$src")" = 1
sed -e '/^from basicsr.utils.registry import ARCH_REGISTRY$/d' -e '/^@ARCH_REGISTRY.register()$/d' "$src" > "$root/dfrsc_inference.py"
