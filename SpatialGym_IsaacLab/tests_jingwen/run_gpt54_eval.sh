#!/bin/bash
# Run GPT-5.4 evaluation on CameraRelocalization for all 3 datasets.
#
# One Isaac Sim process per dataset (can't mix lighting presets), then
# generate a per-run HTML viewer + a top-level index.

set -e
cd "$(dirname "$0")/.."

export ISAACLAB_PYTHONPATH="/root/IsaacLab/source/isaaclab:/root/IsaacLab/source/isaaclab_tasks:/root/IsaacLab/source/isaaclab_assets:/root/IsaacLab/source/isaaclab_rl"
export SPATIALGYM_PYTHONPATH="$(pwd)/source/spatial_gym_core:$(pwd)/source/spatial_gym_environmental:$(pwd)/source/spatial_gym_figural"
export PYTHONPATH="${ISAACLAB_PYTHONPATH}:${SPATIALGYM_PYTHONPATH}:${PYTHONPATH}"

if [ -z "${OPENAI_API_KEY}" ]; then
    echo "ERROR: OPENAI_API_KEY not set" >&2
    exit 1
fi

PYTHON=/home/user/isaacsim/python.sh
TASK=SpatialGym-CameraRelocalization-v0
MODEL=gpt-5.4
LOG_DIR=/home/user/jingwen/SpatialGym/logs
MAX_TURNS=15
NUM_VAR=1
NUM_REP=2
CAM_RES=384

declare -A MANIFESTS=(
    [interioragent]=/home/user/jingwen/Data/manifest_test_ia.json
    [internscenes-gen]=/home/user/jingwen/Data/manifest_test_intern.json
    [scenesmith]=/home/user/jingwen/Data/manifest_test_scenesmith.json
)

RUN_STAMP=$(date +%Y%m%d_%H%M%S)
TOP_OUT=${LOG_DIR}/gpt54_eval_${RUN_STAMP}
mkdir -p "$TOP_OUT"

declare -A RUN_DIRS=()
for ds in interioragent internscenes-gen scenesmith; do
    echo "=========================================="
    echo "=== dataset: $ds"
    echo "=========================================="
    BEFORE=$(ls -dt ${LOG_DIR}/${TASK}/${MODEL}/run_* 2>/dev/null | head -n1 || true)
    "$PYTHON" scripts/evaluate.py \
        --task "$TASK" \
        --agent api \
        --headless \
        --max_turns "$MAX_TURNS" \
        --save_trajectories \
        --log_dir "$LOG_DIR" \
        --log_image_envs 4 \
        env.manifest="${MANIFESTS[$ds]}" \
        env.num_variations="$NUM_VAR" \
        env.num_repeats="$NUM_REP" \
        env.difficulty=1 \
        env.camera_width="$CAM_RES" \
        env.camera_height="$CAM_RES" \
        agent.model="$MODEL"
    AFTER=$(ls -dt ${LOG_DIR}/${TASK}/${MODEL}/run_* 2>/dev/null | head -n1)
    if [ "$AFTER" = "$BEFORE" ]; then
        echo "ERROR: no new run_ directory created for $ds" >&2
        exit 1
    fi
    RUN_DIRS[$ds]="$AFTER"
    echo "=== $ds run dir: $AFTER"

    # Per-dataset website
    python3 tests_jingwen/generate_eval_website.py \
        --run-dir "$AFTER" \
        --task "$TASK" \
        --out-dir "${TOP_OUT}/${ds}"
done

# Top-level HTML linking the three
python3 tests_jingwen/build_gpt54_index.py \
    --root "$TOP_OUT" \
    --runs "interioragent=${RUN_DIRS[interioragent]}" \
           "internscenes-gen=${RUN_DIRS[internscenes-gen]}" \
           "scenesmith=${RUN_DIRS[scenesmith]}"

echo "=========================================="
echo "DONE"
echo "  Open: http://localhost:8889${TOP_OUT#/home/user}/index.html"
echo "=========================================="
