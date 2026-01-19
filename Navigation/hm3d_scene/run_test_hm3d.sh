#!/bin/bash

# Test loading an HM3D scene
export OMNI_KIT_ALLOW_ROOT=1

# Set DISPLAY for GUI (try to detect if not set)
if [ -z "$DISPLAY" ]; then
    # Try common display values
    if [ -e /tmp/.X11-unix/X0 ]; then
        export DISPLAY=:0
    elif [ -e /tmp/.X11-unix/X1 ]; then
        export DISPLAY=:1
    else
        export DISPLAY=:0  # Default fallback
    fi
    echo "DISPLAY was not set, setting to: $DISPLAY"
else
    echo "Using existing DISPLAY: $DISPLAY"
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ISAACSIM_DIR="/home/user/isaacsim"

cd "$ISAACSIM_DIR"

# Run the script
# You must provide either --scene_id or --scene_path
# Example: ./run_test_hm3d.sh --scene_id 00000-kfPV7w3FaU5
# Example: ./run_test_hm3d.sh --scene_path /full/path/to/scene.usd
./python.sh "$SCRIPT_DIR/scripts/01_test_hm3d_scene.py" "$@"

