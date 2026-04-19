#!/bin/bash
# Full end-to-end validation: preprocess + render for all 3 datasets + HTML.
#
# Each dataset runs in two separate IsaacSim-python processes (preprocess and
# render must not share a process — preprocess imports pxr which conflicts
# with Isaac Sim's bundled USD bindings).

set -e
cd "$(dirname "$0")/.."

export ISAACLAB_PYTHONPATH="/root/IsaacLab/source/isaaclab:/root/IsaacLab/source/isaaclab_tasks:/root/IsaacLab/source/isaaclab_assets:/root/IsaacLab/source/isaaclab_rl"
export SPATIALGYM_PYTHONPATH="$(pwd)/source/spatial_gym_core:$(pwd)/source/spatial_gym_environmental:$(pwd)/source/spatial_gym_figural"
export PYTHONPATH="${ISAACLAB_PYTHONPATH}:${SPATIALGYM_PYTHONPATH}:${PYTHONPATH}"

PYTHON=/home/user/isaacsim/python.sh
DATASETS=("interioragent" "internscenes-gen" "scenesmith")

for ds in "${DATASETS[@]}"; do
    echo "=========================================="
    echo "=== dataset: $ds (preprocess)"
    echo "=========================================="
    "$PYTHON" tests_jingwen/validate_preprocess.py --dataset "$ds"

    echo "=========================================="
    echo "=== dataset: $ds (render)"
    echo "=========================================="
    "$PYTHON" tests_jingwen/validate_render.py --dataset "$ds"
done

echo "=========================================="
echo "=== building HTML"
echo "=========================================="
python3 tests_jingwen/validate_build_html.py

echo "=========================================="
echo "DONE. Open:"
echo "  http://localhost:8889/jingwen/SpatialGym/logs/validate_pipeline/index.html"
echo "=========================================="
