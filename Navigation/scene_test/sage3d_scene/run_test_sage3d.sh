#!/bin/bash
# Test loading a SAGE-3D scene in Isaac Sim (GUI explore, not headless by default).

export OMNI_KIT_ALLOW_ROOT=1
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ISAAC_SIM_DIR="${ISAAC_SIM_DIR:-/home/user/isaacsim}"

if [ -z "$DISPLAY" ]; then
    if [ -e /tmp/.X11-unix/X0 ]; then
        export DISPLAY=:0
    elif [ -e /tmp/.X11-unix/X1 ]; then
        export DISPLAY=:1
    else
        export DISPLAY=:0
    fi
    echo "DISPLAY was not set, using: $DISPLAY"
fi

cd "$ISAAC_SIM_DIR" || exit 1
./python.sh "$SCRIPT_DIR/scripts/01_test_sage3d_scene.py" "$@"
