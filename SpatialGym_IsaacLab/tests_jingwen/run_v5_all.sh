#!/bin/bash
# Run all v5 HDRI dome configs sequentially, each in its own process.
# IsaacSim can't create multiple envs in one process, so we loop externally.

set -e
cd /home/user/jingwen/SpatialGym/SpatialGym_IsaacLab

export ISAACLAB_PYTHONPATH="/root/IsaacLab/source/isaaclab:/root/IsaacLab/source/isaaclab_tasks:/root/IsaacLab/source/isaaclab_assets:/root/IsaacLab/source/isaaclab_rl"
export SPATIALGYM_PYTHONPATH="$(pwd)/source/spatial_gym_core:$(pwd)/source/spatial_gym_environmental:$(pwd)/source/spatial_gym_figural"
export PYTHONPATH="${ISAACLAB_PYTHONPATH}:${SPATIALGYM_PYTHONPATH}:${PYTHONPATH}"

SCRIPT=tests_jingwen/diag_grey_backdrop_v5_single.py
PYTHON=/home/user/isaacsim/python.sh

# 3 textures x 4 intensity levels = 12 configs
# Format: texture dome_i dome_e config_name
CONFIGS=(
    "overcast  5.0   2.0  overcast_eff20x"
    "overcast  10.0  3.0  overcast_eff80x"
    "overcast  100.0 0.0  overcast_eff100x"
    "overcast  100.0 1.0  overcast_eff200x"
    "sunset    5.0   2.0  sunset_eff20x"
    "sunset    10.0  3.0  sunset_eff80x"
    "sunset    100.0 0.0  sunset_eff100x"
    "sunset    100.0 1.0  sunset_eff200x"
    "dusk      5.0   2.0  dusk_eff20x"
    "dusk      10.0  3.0  dusk_eff80x"
    "dusk      100.0 0.0  dusk_eff100x"
    "dusk      100.0 1.0  dusk_eff200x"
)

TOTAL=${#CONFIGS[@]}
echo "=== Running $TOTAL configs ==="

for i in "${!CONFIGS[@]}"; do
    read -r TEX DOME_I DOME_E NAME <<< "${CONFIGS[$i]}"
    echo ""
    echo "=========================================="
    echo "[$(($i+1))/$TOTAL] $NAME"
    echo "=========================================="
    $PYTHON $SCRIPT \
        --texture "$TEX" \
        --dome-i "$DOME_I" \
        --dome-e "$DOME_E" \
        --config-name "$NAME" \
        2>&1 | grep -E "\[patch\]|\[result\]|\[saved\]|Error|Traceback" || true
    echo "[done] $NAME"
done

echo ""
echo "=== ALL DONE ==="
