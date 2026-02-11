#!/bin/bash

# Simple wrapper to run the InternScenes test script in Isaac Sim (GUI mode).
#
# Usage:
#   cd /home/user/jingwen/SpatialGym/Navigation/scene_test/internscene_scene
#   /home/user/isaacsim/python.sh scripts/01_test_internscene_scene.py

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

/home/user/isaacsim/python.sh "${SCRIPT_DIR}/scripts/01_test_internscene_scene.py" "$@"



