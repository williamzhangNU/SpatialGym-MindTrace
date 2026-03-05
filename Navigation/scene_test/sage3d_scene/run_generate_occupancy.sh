#!/bin/bash
# Generate occupancy map from SAGE-3D collision USD (Isaac Sim headless).
# Run from machine with Isaac Sim installed; use: ./run_generate_occupancy.sh --scene_dir <path> --headless

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ISAAC_SIM_DIR="${ISAAC_SIM_DIR:-/home/user/isaacsim}"

export OMNI_KIT_ALLOW_ROOT=1
export ISAAC_PATH="$ISAAC_SIM_DIR"
cd "$ISAAC_SIM_DIR" || exit 1

./python.sh "$SCRIPT_DIR/scripts/generate_occupancy_map.py" "$@"
