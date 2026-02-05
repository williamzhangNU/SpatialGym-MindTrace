#!/bin/bash

# Step 2: Test loading a specific environment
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

# Run the script - Python script has its own default (hospital.usd)
# You can override by passing --env_url argument
# Example: ./run_step2_test.sh --env_url /Isaac/Environments/Office/office.usd
./python.sh "$SCRIPT_DIR/scripts/02_test_environment.py" "$@"

