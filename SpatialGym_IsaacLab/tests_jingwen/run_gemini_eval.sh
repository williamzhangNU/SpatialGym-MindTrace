#!/bin/bash
# Run Gemini evaluation on CameraRelocalization for all 3 datasets.
#
# One Isaac Sim process per dataset (can't mix lighting presets), then
# generate a per-run HTML viewer + a top-level index.
#
# Mirror of run_gpt54_eval.sh — only the model is swapped. Gemini is
# accessed through the OpenAI-compatible Generative Language endpoint
# (see core/agents/providers/__init__.py: gemini- prefix → GOOGLE_API_KEY).

set -euo pipefail
cd "$(dirname "$0")/.."

export ISAACLAB_PYTHONPATH="/root/IsaacLab/source/isaaclab:/root/IsaacLab/source/isaaclab_tasks:/root/IsaacLab/source/isaaclab_assets:/root/IsaacLab/source/isaaclab_rl"
export SPATIALGYM_PYTHONPATH="$(pwd)/source/spatial_gym_core:$(pwd)/source/spatial_gym_environmental:$(pwd)/source/spatial_gym_figural"
export PYTHONPATH="${ISAACLAB_PYTHONPATH}:${SPATIALGYM_PYTHONPATH}:${PYTHONPATH:-}"

if [ -f /home/user/api_keys.sh ]; then
    # shellcheck disable=SC1091
    source /home/user/api_keys.sh
fi
if [ -z "${GOOGLE_API_KEY:-}" ]; then
    echo "ERROR: GOOGLE_API_KEY not set. Add it to /home/user/api_keys.sh or export it." >&2
    exit 1
fi

PYTHON=/home/user/isaacsim/python.sh
TASK=SpatialGym-CameraRelocalization-v0
MODEL=${1:-gemini-2.5-flash}
LOG_DIR=/home/user/jingwen/SpatialGym/logs
MAX_TURNS=40
CAM_RES=384

declare -A MANIFESTS=(
    [interioragent]=/home/user/jingwen/Data/manifest_test_ia.json
    [internscenes-gen]=/home/user/jingwen/Data/manifest_test_intern.json
    [scenesmith]=/home/user/jingwen/Data/manifest_test_scenesmith.json
)
# Per-dataset (num_variations, num_repeats) — K×B = parallel envs in that
# Isaac Sim run. Use every scene in the manifest once (B=1) so each eval
# image comes from a distinct scene, maximising visual diversity.
declare -A NUM_VAR=(
    [interioragent]=2
    [internscenes-gen]=7
    [scenesmith]=4
)
declare -A NUM_REP=(
    [interioragent]=1
    [internscenes-gen]=1
    [scenesmith]=1
)

RUN_STAMP=$(date +%Y%m%d_%H%M%S)
TOP_OUT=${LOG_DIR}/gemini_eval_${RUN_STAMP}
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
        env.manifest="${MANIFESTS[$ds]}" \
        env.num_variations="${NUM_VAR[$ds]}" \
        env.num_repeats="${NUM_REP[$ds]}" \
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

# Top-level HTML linking the three datasets
python3 tests_jingwen/build_eval_index.py \
    --root "$TOP_OUT" \
    --model-label "Gemini 2.5 Flash" \
    --runs "interioragent=${RUN_DIRS[interioragent]}" \
           "internscenes-gen=${RUN_DIRS[internscenes-gen]}" \
           "scenesmith=${RUN_DIRS[scenesmith]}"

echo "=========================================="
echo "DONE"
echo "  Open: http://localhost:8889${TOP_OUT#/home/user}/index.html"
echo "=========================================="
