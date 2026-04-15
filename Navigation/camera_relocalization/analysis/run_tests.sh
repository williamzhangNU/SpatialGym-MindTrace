#!/bin/bash
# ============================================================
# Batch re-render camera_reloc_test for all scenes × all difficulties
# ============================================================
#
# Runs test_camera_reloc.py for each scene with d1/d2/d3.
# Each run: 2 scenarios per difficulty (fast; enough for website2).
#
# Usage:
#   ./run_tests.sh
#   ./run_tests.sh --num-scenarios 3   # more scenarios per difficulty
#
# Prerequisites:
#   - IsaacSim / isaacsim python.sh available at /home/user/isaacsim/python.sh
#   - Run from any directory; paths are absolute
# ============================================================

set -euo pipefail

NUM_SCENARIOS=2
while [[ $# -gt 0 ]]; do
    case "$1" in
        --num-scenarios) NUM_SCENARIOS="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

PYTHON=/home/user/isaacsim/python.sh
TEST_SCRIPT=/home/user/jingwen/SpatialGym/Navigation/camera_relocalization/test_camera_reloc.py
DATA_DIR=/home/user/jingwen/Data/test_subset

export PYTHONPATH=/root/IsaacLab/source/isaaclab:/root/IsaacLab/source/isaaclab_contrib:/root/IsaacLab/source/isaaclab_tasks:/root/IsaacLab/source/isaaclab_assets:/root/IsaacLab/source/isaaclab_rl:/home/user/jingwen/SpatialGym/SpatialGym_IsaacLab/source/spatial_gym_core:/home/user/jingwen/SpatialGym/Navigation

# ── Scene list: (scene_dir, usd_path) ────────────────────────────────────────
declare -a SCENE_DIRS
declare -a SCENE_USDS

# InteriorAgent
SCENE_DIRS+=("$DATA_DIR/interioragent/kujiale_0003")
SCENE_USDS+=("$DATA_DIR/interioragent/kujiale_0003/kujiale_0003.usda")

SCENE_DIRS+=("$DATA_DIR/interioragent/kujiale_0035")
SCENE_USDS+=("$DATA_DIR/interioragent/kujiale_0035/kujiale_0035.usda")

# InternScenes-gen
SCENE_DIRS+=("$DATA_DIR/internscenes-gen/bedroom/10038")
SCENE_USDS+=("$DATA_DIR/internscenes-gen/bedroom/10038/composed_scene.usd")

SCENE_DIRS+=("$DATA_DIR/internscenes-gen/bedroom/12211")
SCENE_USDS+=("$DATA_DIR/internscenes-gen/bedroom/12211/composed_scene.usd")

SCENE_DIRS+=("$DATA_DIR/internscenes-gen/bedroom/12277")
SCENE_USDS+=("$DATA_DIR/internscenes-gen/bedroom/12277/composed_scene.usd")

SCENE_DIRS+=("$DATA_DIR/internscenes-gen/diningroom/12002")
SCENE_USDS+=("$DATA_DIR/internscenes-gen/diningroom/12002/composed_scene.usd")

SCENE_DIRS+=("$DATA_DIR/internscenes-gen/livingroom/6007")
SCENE_USDS+=("$DATA_DIR/internscenes-gen/livingroom/6007/composed_scene.usd")

SCENE_DIRS+=("$DATA_DIR/internscenes-gen/livingroom/6421")
SCENE_USDS+=("$DATA_DIR/internscenes-gen/livingroom/6421/composed_scene.usd")

SCENE_DIRS+=("$DATA_DIR/internscenes-gen/livingroom/7209")
SCENE_USDS+=("$DATA_DIR/internscenes-gen/livingroom/7209/composed_scene.usd")

# SceneSmith (top-level USDA inside mujoco/usd/)
SCENE_DIRS+=("$DATA_DIR/scenesmith/house/scene_047")
SCENE_USDS+=("$DATA_DIR/scenesmith/house/scene_047/mujoco/usd/scene_scene_047.usda")

SCENE_DIRS+=("$DATA_DIR/scenesmith/house/scene_099")
SCENE_USDS+=("$DATA_DIR/scenesmith/house/scene_099/mujoco/usd/scene_scene_099.usda")

SCENE_DIRS+=("$DATA_DIR/scenesmith/room/scene_081")
SCENE_USDS+=("$DATA_DIR/scenesmith/room/scene_081/mujoco/usd/scene_scene_081.usda")

SCENE_DIRS+=("$DATA_DIR/scenesmith/room/scene_120")
SCENE_USDS+=("$DATA_DIR/scenesmith/room/scene_120/mujoco/usd/scene_scene_120.usda")

# ── Run ──────────────────────────────────────────────────────────────────────
N=${#SCENE_DIRS[@]}
echo "============================================================"
echo "Batch test render: $N scenes × 3 difficulties = $((N * 3)) runs"
echo "Scenarios per run: $NUM_SCENARIOS"
echo "============================================================"

total=$((N * 3))
done_count=0

for i in "${!SCENE_DIRS[@]}"; do
    scene_dir="${SCENE_DIRS[$i]}"
    scene_usd="${SCENE_USDS[$i]}"
    scene_name="$(basename "$scene_dir")"

    for diff in 1 2 3; do
        done_count=$((done_count + 1))
        echo ""
        echo "[$done_count/$total] $scene_name  difficulty=$diff"
        echo "  USD: $scene_usd"

        "$PYTHON" "$TEST_SCRIPT" \
            --scene-usd "$scene_usd" \
            --difficulty "$diff" \
            --num-scenarios "$NUM_SCENARIOS" \
            --out-dir "$scene_dir/camera_reloc_d${diff}" \
            --headless \
            || echo "  [WARN] Failed: $scene_name d$diff — continuing"
    done
done

echo ""
echo "============================================================"
echo "All renders done. Now regenerate website2:"
echo "  python Navigation/camera_relocalization/analysis/generate_website2.py"
echo "============================================================"
