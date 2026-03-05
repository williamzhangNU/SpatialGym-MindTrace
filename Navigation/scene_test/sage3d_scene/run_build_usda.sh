#!/bin/bash
# Build SAGE-3D USDA from USDZ + collision in the same scene folder (output to same dir).
# Usage: ./run_build_usda.sh [scene_dir]   e.g. ./run_build_usda.sh /home/user/jingwen/Data/scene_assets/SAGE-3D/0001_839920

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 "$SCRIPT_DIR/scripts/build_sage3d_usda.py" "$@"
