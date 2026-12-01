#!/usr/bin/env bash
set -euo pipefail

task_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
build_dir="$task_dir/build"
if [[ ${1:-} == clean ]]; then
    rm -rf -- "$build_dir"
    exit 0
fi
args=(-DCMAKE_BUILD_TYPE=Release -DDEPTH_CAPTURE_CAMERA_ONLY=OFF)
target=request_capture
if [[ ${1:-} == --camera-only ]]; then
    shift
    target=capture_depth
    args+=(-DDEPTH_CAPTURE_CAMERA_ONLY=ON)
    realsense_prefix="$HOME/zsp/n2-board-check/offline/realsense/usr"
    if [[ -d "$realsense_prefix" ]]; then
        args+=("-DCMAKE_PREFIX_PATH=$realsense_prefix")
    fi
fi

cmake -S "$task_dir" -B "$build_dir" "${args[@]}" "$@"
cmake --build "$build_dir" --target "$target" --parallel 2
