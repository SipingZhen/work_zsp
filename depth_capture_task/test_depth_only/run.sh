#!/usr/bin/env bash
set -euo pipefail

directory=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=${DEPTH_VIEWER_PYTHON:-"$HOME/miniconda3/envs/n2_deploy/bin/python"}
if [[ -z ${DEPTH_VIEWER_PYTHON:-} && ! -x "$python_bin" ]]; then
    python_bin=python3
fi

export PYTHONPATH="$directory/.deps${PYTHONPATH:+:$PYTHONPATH}"
exec "$python_bin" -B "$directory/depth_viewer.py" "$@"
