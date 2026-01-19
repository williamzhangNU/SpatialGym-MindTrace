#!/bin/bash
# Run script to test a Replica scene in Isaac Sim

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ISAAC_SIM_DIR="/home/user/isaacsim"

# Change to Isaac Sim directory
cd "$ISAAC_SIM_DIR" || exit 1

# Run the test script
# Pass all arguments through to the Python script
./python.sh "$SCRIPT_DIR/scripts/01_test_replica_scene.py" "$@"

