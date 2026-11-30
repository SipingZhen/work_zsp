#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
controller="$project/build/him/n2_depth_deploy"
if [[ ! -x "$controller" ]]; then
    echo "HIM controller is missing. Run ./build.sh first." >&2
    exit 1
fi

live_option=--live
expects_value=false
for arg in "$@"; do
    if $expects_value; then
        expects_value=false
        continue
    fi
    case "$arg" in
        --check|--help|-h|--ethercat-interface) exec "$controller" "$@" ;;
        --live) live_option= ;;
        --model|--threads|--camera-fps|--inference-frames) expects_value=true ;;
    esac
done

if [[ -n "$live_option" ]]; then
    set -- "$live_option" "$@"
fi
interface=$("$controller" --ethercat-interface)
if (( EUID != 0 )); then
    sudo -- ip link set dev "$interface" up
    exec sudo -- "$controller" "$@"
fi
ip link set dev "$interface" up
exec "$controller" "$@"
