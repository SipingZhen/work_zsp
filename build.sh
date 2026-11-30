#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
build="$project/build"
if [[ ${1:-} == clean ]]; then
    rm -rf -- "$build"
    exit 0
fi

exec "$project/scripts/build_him_x86.sh" "$@"
