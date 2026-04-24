#!/bin/bash
# Full end-to-end validation: preprocess + render for all 3 datasets + HTML.
#
# Iterates every scene in each dataset's test manifest so the final report
# shows multiple scenes per dataset (reduces per-scene bias). Each scene
# runs preprocess and render in separate IsaacSim-python processes
# (preprocess imports pxr which conflicts with Isaac Sim's bundled USD).

set -e
cd "$(dirname "$0")/.."

export ISAACLAB_PYTHONPATH="/root/IsaacLab/source/isaaclab:/root/IsaacLab/source/isaaclab_tasks:/root/IsaacLab/source/isaaclab_assets:/root/IsaacLab/source/isaaclab_rl"
export SPATIALGYM_PYTHONPATH="$(pwd)/source/spatial_gym_core:$(pwd)/source/spatial_gym_environmental:$(pwd)/source/spatial_gym_figural"
export PYTHONPATH="${ISAACLAB_PYTHONPATH}:${SPATIALGYM_PYTHONPATH}:${PYTHONPATH}"

PYTHON=/home/user/isaacsim/python.sh
DATA_DIR=/home/user/jingwen/Data
declare -A MANIFESTS=(
    ["interioragent"]="$DATA_DIR/manifest_test_ia.json"
    ["internscenes-gen"]="$DATA_DIR/manifest_test_intern.json"
    ["scenesmith"]="$DATA_DIR/manifest_test_scenesmith.json"
)
DATASETS=("interioragent" "internscenes-gen" "scenesmith")

# Clean previous run so stale scene dirs don't sneak into the HTML.
# The validate scripts default their --out-dir to the absolute path below
# (one level above SpatialGym_IsaacLab), not the in-repo logs/, so target
# that path for the rm.
OUT_DIR=/home/user/jingwen/SpatialGym/logs/validate_pipeline
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

for ds in "${DATASETS[@]}"; do
    manifest="${MANIFESTS[$ds]}"
    n_scenes=$(python3 -c "import json; print(len(json.load(open('$manifest'))['scenes']))")
    echo "=========================================="
    echo "=== dataset: $ds  ($n_scenes scenes)"
    echo "=========================================="
    for (( i=0; i<n_scenes; i++ )); do
        echo "--- $ds scene $i / $((n_scenes-1)) (preprocess)"
        "$PYTHON" tests_jingwen/validate_preprocess.py --dataset "$ds" --scene-index "$i"
        echo "--- $ds scene $i / $((n_scenes-1)) (render)"
        "$PYTHON" tests_jingwen/validate_render.py --dataset "$ds" --scene-index "$i"
    done
done

echo "=========================================="
echo "=== building HTML"
echo "=========================================="
python3 tests_jingwen/validate_build_html.py

echo "=========================================="
echo "DONE. Open:"
echo "  http://localhost:8889/jingwen/SpatialGym/logs/validate_pipeline/index.html"
echo "=========================================="
