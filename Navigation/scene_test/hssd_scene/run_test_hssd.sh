#!/bin/bash

# Test loading an HSSD scene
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

# Run the script - Python script has default scene_id (102343992)
# You can override by passing --scene_id or --scene_path argument
# Example: ./run_test_hssd.sh --scene_id 102344022
# Example: ./run_test_hssd.sh --scene_path /full/path/to/scene.usd
./python.sh "$SCRIPT_DIR/scripts/01_test_hssd_scene.py" "$@"

