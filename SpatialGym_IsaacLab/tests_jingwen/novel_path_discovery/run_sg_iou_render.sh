#!/bin/bash
# Render S/G FOV-IoU examples for all 13 scenes via one Isaac Sim process per scene.
#
# Isaac Sim accumulates state across env create/destroy within a single process and
# hangs after ~1 scene; the only reliable workaround is one subprocess per scene
# (same pattern as tests_jingwen/run_validate.sh). Datasets are processed
# sequentially (different datasets cannot be parallelized due to GPU pressure).
set -e
cd "$(dirname "$0")/../.."

export ISAACLAB_PYTHONPATH="/root/IsaacLab/source/isaaclab:/root/IsaacLab/source/isaaclab_tasks:/root/IsaacLab/source/isaaclab_assets:/root/IsaacLab/source/isaaclab_rl"
export SPATIALGYM_PYTHONPATH="$(pwd)/source/spatial_gym_core:$(pwd)/source/spatial_gym_environmental:$(pwd)/source/spatial_gym_figural"
export PYTHONPATH="${ISAACLAB_PYTHONPATH}:${SPATIALGYM_PYTHONPATH}:${PYTHONPATH}"

PYTHON=/home/user/isaacsim/python.sh
SCRIPT=tests_jingwen/novel_path_discovery/render_sg_iou_examples.py
RECORDS=/home/user/jingwen/Data/sg_iou_analysis/sg_iou_records.json

# Order: interioragent (2), internscenes-gen (7), scenesmith (4) — same dataset order as
# sg_iou_analysis.py so it's predictable.
SCENES=(
    "interioragent__kujiale_0003"
    "interioragent__kujiale_0035"
    "internscenes-gen__10038_bedroom"
    "internscenes-gen__12211_bedroom"
    "internscenes-gen__12277_bedroom"
    "internscenes-gen__12002_diningroom"
    "internscenes-gen__6007_livingroom"
    "internscenes-gen__6421_livingroom"
    "internscenes-gen__7209_livingroom"
    "scenesmith__scene_047_house"
    "scenesmith__scene_099_house"
    "scenesmith__scene_081_room"
    "scenesmith__scene_120_room"
)

for i in "${!SCENES[@]}"; do
    scene_id="${SCENES[$i]}"
    echo "=========================================="
    echo "[$((i+1))/${#SCENES[@]}] $scene_id"
    echo "=========================================="
    "$PYTHON" "$SCRIPT" --scene-id "$scene_id" --records "$RECORDS"
done

# Final pass: aggregate pair_meta.json files and build HTML (no Isaac Sim needed)
echo "=========================================="
echo "Building index.html"
echo "=========================================="
python3 "$SCRIPT" --build-html --records "$RECORDS"

echo "=========================================="
echo "DONE. http://localhost:8889/jingwen/Data/sg_iou_analysis/index.html"
echo "=========================================="
