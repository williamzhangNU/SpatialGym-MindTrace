#!/bin/bash

# Simple wrapper to run the InteriorAgent scene test script in Isaac Sim (GUI mode).
#
# Usage:
#   cd /home/user/jingwen/SpatialGym/Navigation/scene_test/interioragent_scene
#   /home/user/isaacsim/python.sh scripts/01_test_interioragent_scene.py

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

/home/user/isaacsim/python.sh "${SCRIPT_DIR}/scripts/01_test_interioragent_scene.py" "$@"



