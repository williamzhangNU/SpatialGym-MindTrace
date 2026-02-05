#!/bin/bash

# Step 1: List available environments (headless mode, no GUI needed)
export OMNI_KIT_ALLOW_ROOT=1

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ISAACSIM_DIR="/home/user/isaacsim"

cd "$ISAACSIM_DIR"
./python.sh "$SCRIPT_DIR/scripts/01_list_environments.py"

