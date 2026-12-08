#!/usr/bin/env bash
# Ubuntu Jammy. Install into the experiment directory using the local apt index.
set -euo pipefail
root=$PWD
release=$root/artifacts/recent/rs-practical/rolling_shutter_made_practical-d8340562be6a84a879e13ae61548f96cbdf807dd
work=$root/artifacts/rs-build
py=$root/.venv/bin/python
mkdir -p "$work/debs" "$work/sysroot" "$work/config"
packages=(libtbb2)
for mod in core imgproc calib3d flann features2d highgui imgcodecs videoio; do
    packages+=("libopencv-${mod}-dev")
done
for mod in core imgproc calib3d flann features2d; do packages+=("libopencv-${mod}4.5d"); done
for pkg in "${packages[@]}"; do
    meta=$(LC_ALL=C apt-cache show "$pkg")
    rel=$(awk '/^Filename:/{print $2; exit}' <<< "$meta")
    hash=$(awk '/^SHA256:/{print $2; exit}' <<< "$meta")
    file="$work/debs/${rel##*/}"
    if ! test -f "$file"; then
        curl --proxy http://127.0.0.1:7897 --retry 4 -fLsS "https://archive.ubuntu.com/ubuntu/$rel" -o "$file.part"
        mv "$file.part" "$file"
    fi
    echo "$hash  $file" | sha256sum -c -
    dpkg-deb -x "$file" "$work/sysroot"
done
nexus=https://nexus.infra.agibot.com/repository/pypi-proxy/simple
"$HOME/.local/bin/uv" pip install --python "$py" --target "$work/pkg" --index-url "$nexus" pybind11==2.13.6 ||
    "$HOME/.local/bin/uv" pip install --python "$py" --target "$work/pkg" --index-url https://pypi.tuna.tsinghua.edu.cn/simple pybind11==2.13.6
export PYTHONPATH="$work/pkg"
lib=$work/sysroot/usr/lib/x86_64-linux-gnu
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cat > "$work/config/OpenCVConfig.cmake" <<CMAKE
set(OpenCV_FOUND TRUE)
set(OpenCV_INCLUDE_DIRS "$work/sysroot/usr/include/opencv4")
set(OpenCV_LIBS "$lib/libopencv_calib3d.so" "$lib/libopencv_core.so")
CMAKE
cmake -S "$release/external/superansac" -B "$work/build" \
    -DOpenCV_DIR="$work/config" -Dpybind11_DIR="$("$py" -m pybind11 --cmakedir)" \
    -DPython_EXECUTABLE="$py" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$work/install"
cmake --build "$work/build" -j 4
cmake --install "$work/build"
PYTHONPATH="$work/install:$PYTHONPATH" "$py" -c 'import pysuperansac as p; assert hasattr(p,"estimateRSEssentialMatrix7AC"); print(p.__file__)'
