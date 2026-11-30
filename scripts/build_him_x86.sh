#!/usr/bin/env bash
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
args=(-DN2_HIM_X86=ON -DCMAKE_BUILD_TYPE=Release)
realsense_prefix="$HOME/zsp/n2-board-check/offline/realsense/usr"
if [[ -d "$realsense_prefix" ]]; then
    args+=("-DCMAKE_PREFIX_PATH=$realsense_prefix")
fi
if pybind_dir=$(python3 -m pybind11 --cmakedir 2>/dev/null); then
    args+=("-Dpybind11_DIR=$pybind_dir")
fi
cmake -S "$project" -B "$project/build/him" "${args[@]}" "$@"
cmake --build "$project/build/him" --target n2_depth_deploy --clean-first --parallel 2
