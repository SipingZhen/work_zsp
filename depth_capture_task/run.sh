#!/usr/bin/env bash
set -euo pipefail

task_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$task_dir"
capture="$task_dir/build/request_capture"
build='./build.sh'
if [[ ${1:-} == --camera-only ]]; then
    shift
    capture="$task_dir/build/capture_depth"
    build='./build.sh --camera-only'
fi

if [[ ! -x "$capture" ]]; then
    echo "Depth capture tool is missing. Run $build first." >&2
    exit 1
fi

exec "$capture" "$@"
