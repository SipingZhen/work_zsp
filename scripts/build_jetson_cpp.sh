#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
native=${N2_NATIVE_ROOT:-$HOME/zsp_deploy/n2-native}
build=${N2_CPP_BUILD_DIR:-$native/cpp-build}
env_dir=$native/env
deps=$native/cpp-deps

# Use the glibc 2.27-compatible ONNX Runtime already installed on Xavier NX.
mapfile -t libraries < <(find "$env_dir/lib" -maxdepth 5 -type f -name 'libonnxruntime.so.*.*.*')
if (( ${#libraries[@]} != 1 )) || [[ ! -r ${libraries[0]} ]]; then
    echo "Expected one ONNX Runtime library under $env_dir; configure the native environment first" >&2
    exit 1
fi
for dependency in "$deps/include/onnxruntime_cxx_api.h" \
                  "$deps/include/nlohmann/json.hpp" \
                  "$native/sdk/lib/libddscxx.so" \
                  "$native/build-n2/n2-sdk-selected.o"; do
    if [[ ! -r $dependency ]]; then
        echo "Missing Jetson build dependency: $dependency" >&2
        exit 1
    fi
done
mkdir -p "$deps/lib"
ln -sfn -- "${libraries[0]}" "$deps/lib/libonnxruntime.so.1"

# The compiler sysroot is older than the host libraries used by ONNX Runtime and RealSense.
cmake -S "$project" -B "$build" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$env_dir/bin/ninja" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="$env_dir/bin/aarch64-conda-linux-gnu-gcc" \
    -DCMAKE_CXX_COMPILER="$env_dir/bin/aarch64-conda-linux-gnu-g++" \
    -DCMAKE_CXX_FLAGS="-I$env_dir/include" \
    -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
    -DCMAKE_PREFIX_PATH="$env_dir;$native/miniforge;/usr/local" \
    -DCMAKE_BUILD_RPATH="$native/sdk/lib;$env_dir/lib;$deps/lib;/usr/local/lib" \
    -DBUILD_CPP_EXAMPLES=OFF -DBUILD_PYTHON_BINDINGS=OFF -DBUILD_CPP_DEPTH=ON \
    -DN2_DDS_ROOT="$native/sdk" -DN2_SDK_LIBRARY="$native/build-n2/n2-sdk-selected.o" \
    -DN2_SDK_GLIBC_SINGLE_THREADED_COMPAT=ON \
    -DONNXRUNTIME_INCLUDE_DIR="$deps/include" -DONNXRUNTIME_LIBRARY="$deps/lib/libonnxruntime.so.1" \
    -DNLOHMANN_JSON_INCLUDE_DIR="$deps/include"
cmake --build "$build" --target n2_depth_deploy --parallel 3

dependencies=$(ldd -r "$build/n2_depth_deploy" 2>&1)
if grep -Eq 'not found|undefined symbol' <<< "$dependencies"; then
    printf '%s\n' "$dependencies" >&2
    exit 1
fi
