#!/usr/bin/env bash
set -euo pipefail
base=artifacts/recent/rs-practical/rolling_shutter_made_practical-d8340562be6a84a879e13ae61548f96cbdf807dd
inc=$base/external/superansac/include
build=artifacts/rsvi-direct-ba
mkdir -p "$build"
cmp "$inc/estimators/solver_rs_essential_matrix_bundle_adjustment.h" "$base/rs_overlay/include/estimators/solver_rs_essential_matrix_bundle_adjustment.h"
g++ -std=c++17 -O2 -DNDEBUG -fPIC -shared -I/usr/include/eigen3 -I"$inc" \
    scripts/registration/recent/rsvi_direct_ba.cpp -o "$build/direct.partial.so"
mv "$build/direct.partial.so" "$build/direct.so"
g++ --version > "$build/compiler.txt"
sha256sum "$build/direct.so" scripts/registration/recent/rsvi_direct_ba.cpp \
    "$inc"/estimators/{solver_rs_essential_matrix_bundle_adjustment.h,rs_utils.h} > "$build/manifest.sha256"
