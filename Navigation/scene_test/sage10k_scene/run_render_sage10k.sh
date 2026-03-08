#!/bin/bash

export OMNI_KIT_ALLOW_ROOT=1

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ISAACSIM_DIR="/home/user/isaacsim"
RENDER_SCRIPT="/home/user/jingwen/SpatialGym/Navigation/filter_test/sage-10k/render_sage10k_images.py"

if [ -z "$DISPLAY" ]; then
    if [ -e /tmp/.X11-unix/X0 ]; then
        export DISPLAY=:0
    elif [ -e /tmp/.X11-unix/X1 ]; then
        export DISPLAY=:1
    else
        export DISPLAY=:0
    fi
    echo "DISPLAY was not set, setting to: $DISPLAY"
else
    echo "Using existing DISPLAY: $DISPLAY"
fi

cd "$ISAACSIM_DIR"
./python.sh "$RENDER_SCRIPT" "$@"
