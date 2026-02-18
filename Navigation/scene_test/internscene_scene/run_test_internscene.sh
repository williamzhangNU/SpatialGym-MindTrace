#!/bin/bash

# Test loading and previewing an InternScenes scene.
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

# Run the script - Python script has default scan_id (02b33df9-be2b-2d54-9062-1253be3ce186)
# You can override by passing --scan_id or --scene_path argument
# Example: ./run_test_internscene.sh --scan_id <another_scan_id>
# Example: ./run_test_internscene.sh --scene_path /full/path/to/scene.usd
./python.sh "$SCRIPT_DIR/scripts/01_test_internscene_scene.py" "$@"



