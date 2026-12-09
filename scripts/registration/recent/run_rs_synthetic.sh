#!/usr/bin/env bash
set -euo pipefail
base=artifacts/recent/rs-practical/rolling_shutter_made_practical-d8340562be6a84a879e13ae61548f96cbdf807dd
build=artifacts/rsvi-synthetic
out=outputs/rsvi-synthetic-release
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu:$PWD/$build/release"
mkdir -p "$build" "$out"
stage=$1
if [[ $stage == build ]]; then
    .venv/bin/python scripts/registration/recent/rsvi_synthetic_source.py "$base/benchmark/benchmark_rs_superansac.cpp" "$build/benchmark.cpp"
    # The independently built Python extension uses native Eigen alignment.
    # Compile the core and benchmark with the release's common portable flags.
    cmake -S "$base" -B "$build/release" -DCMAKE_BUILD_TYPE=Release -DOpenCV_DIR="$PWD/artifacts/rs-build/config"
    cmake --build "$build/release" --target superansac_core -j 2
    g++ -std=c++17 -O3 -DNDEBUG -DEIGEN_NO_DEBUG -I/usr/include/eigen3 \
        -I"$base/external" -I"$base/external/superansac/include" -Iartifacts/rs-build/sysroot/usr/include/opencv4 \
        "$build/benchmark.cpp" -L"$build/release" -lsuperansac_core \
        -Lartifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu -lopencv_calib3d -lopencv_core -o "$build/benchmark.tmp"
    mv "$build/benchmark.tmp" "$build/benchmark"
    sha256sum "$build/benchmark" "$build/benchmark.cpp" "$base/benchmark/benchmark_rs_superansac.cpp" \
        "$build/release/libsuperansac_core.so" > "$build/manifest.sha256"
    exit 0
fi
case "$stage" in ac_rs_7direct|gs_5pt|dai_20pt|dai_44pt) ;; *) exit 2;; esac
mkdir -p "$out/$stage"
until [[ -s "$build/manifest.sha256" ]]; do sleep 5; done
sha256sum --quiet -c "$build/manifest.sha256"
export RSVI_SCENE_DIR="$PWD/$out/scenes"
for trial in {0..49}; do
    dst="$out/$stage/$trial.csv"
    if [[ -f $dst ]]; then continue; fi
    RSVI_TRIAL_OFFSET="$trial" "$build/benchmark" --method "$stage" --trials 1 > "$dst.partial"
    .venv/bin/python - "$dst.partial" "$stage" "$trial" <<'PY'
import csv,sys
with open(sys.argv[1]) as f: rows=list(csv.DictReader(f))
assert len(set((r['experiment'],r['param_value']) for r in rows))==len(rows)==31
assert all(r['method']==sys.argv[2] and int(r['trial'])==int(sys.argv[3]) for r in rows)
PY
    mv "$dst.partial" "$dst"
    echo "$stage completed trial $trial"
done
