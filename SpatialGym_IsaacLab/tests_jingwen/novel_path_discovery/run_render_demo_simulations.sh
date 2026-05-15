#!/bin/bash
# Render demo simulations for all 3 showcase scenes — one Isaac Sim subprocess per scene
# (same pattern as run_sg_iou_render.sh — single-process reuse hangs after ~1 scene).
set -e
cd "$(dirname "$0")/../.."

export ISAACLAB_PYTHONPATH="/root/IsaacLab/source/isaaclab:/root/IsaacLab/source/isaaclab_tasks:/root/IsaacLab/source/isaaclab_assets:/root/IsaacLab/source/isaaclab_rl"
export SPATIALGYM_PYTHONPATH="$(pwd)/source/spatial_gym_core:$(pwd)/source/spatial_gym_environmental:$(pwd)/source/spatial_gym_figural"
export PYTHONPATH="${ISAACLAB_PYTHONPATH}:${SPATIALGYM_PYTHONPATH}:${PYTHONPATH}"

PYTHON=/home/user/isaacsim/python.sh
SCRIPT=tests_jingwen/novel_path_discovery/render_demo_simulation.py
DATA_ROOT=/home/user/jingwen/Data/test_subset
OUT_ROOT=/home/user/jingwen/Data/novel_path_demo_viz

# (dataset, scene_key, relative scene_dir, sim_subdir)
SIMS=(
    "interioragent kujiale_0003       $DATA_ROOT/interioragent/kujiale_0003       $OUT_ROOT/sim_kujiale_0003"
    "internscenes-gen 12211           $DATA_ROOT/internscenes-gen/bedroom/12211   $OUT_ROOT/sim_12211_bedroom"
    "scenesmith scene_120             $DATA_ROOT/scenesmith/room/scene_120        $OUT_ROOT/sim_scene_120"
)

for sim in "${SIMS[@]}"; do
    read -r dataset scene_key scene_dir out_dir <<< "$sim"
    echo "=========================================="
    echo "[render] $dataset / $scene_key → $out_dir"
    echo "=========================================="
    "$PYTHON" "$SCRIPT" \
        --dataset "$dataset" --scene-key "$scene_key" \
        --scene-dir "$scene_dir" --out-dir "$out_dir"
done

echo "=========================================="
echo "Building simulation.html"
echo "=========================================="
python3 tests_jingwen/novel_path_discovery/build_simulation_html.py

echo "=========================================="
echo "DONE. http://localhost:8889/jingwen/Data/novel_path_demo_viz/simulation.html"
echo "=========================================="
