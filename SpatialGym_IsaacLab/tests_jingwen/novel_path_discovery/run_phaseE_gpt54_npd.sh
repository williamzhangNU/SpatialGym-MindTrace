#!/bin/bash
# Phase E NPD GPT-5.4 smoke — 3 datasets sequential (lighting presets collide
# if mixed; same constraint as ``run_phaseBend_gpt54.sh``).
#
# K=2 × B=1 per dataset = 2 scenes × 1 repeat × 25 turns max. Reads
# NPD-specific manifests (``manifest_npd_<ds>.json``) and uses the NPD task's
# 25-turn orchestrator cap (§4.5 lock — framework default is 10).
#
# **Framework integration**: thin wrapper around the canonical
# ``scripts/evaluate.py`` entry; same path TODO.md §2.0 expects.
#
# Prerequisite: ``run_phaseE_random_npd.sh`` must have run cleanly first
# (random verifies env/orchestrator integration without API cost).
#
# Usage:
#   ./run_phaseE_gpt54_npd.sh <data-dir> <log-root>
# e.g.
#   ./run_phaseE_gpt54_npd.sh /tmp/phaseBend/data /home/user/jingwen/SpatialGym/logs

set -euo pipefail
cd "$(dirname "$0")/../.."

DATA_DIR="${1:?missing <data-dir>}"
LOG_ROOT="${2:?missing <log-root>}"

export ISAACLABROOT="$HOME/IsaacLab"
export SGROOT="$(pwd)"
export PYTHONPATH="${ISAACLABROOT}/source/isaaclab:${ISAACLABROOT}/source/isaaclab_tasks:${ISAACLABROOT}/source/isaaclab_assets:${ISAACLABROOT}/source/isaaclab_rl:${SGROOT}/source/spatial_gym_core:${SGROOT}/source/spatial_gym_environmental:${SGROOT}/source/spatial_gym_figural:${PYTHONPATH:-}"

if [ -f /home/user/api_keys.sh ]; then
    # shellcheck disable=SC1091
    source /home/user/api_keys.sh
fi
if [ -z "${OPENAI_API_KEY:-}" ]; then
    echo "ERROR: OPENAI_API_KEY not set" >&2; exit 1
fi

PYTHON=/home/user/isaacsim/python.sh
TASK=SpatialGym-NovelPathDiscovery-v0
MODEL=gpt-5.4
# NPD-lock: orchestrator turn cap = 25 (§4.5; Opus B1 lock).
MAX_TURNS=25
CAM_RES=384
NUM_VAR=2
NUM_REP=1

RUN_STAMP=$(date +%Y%m%d_%H%M%S)
TOP_OUT="${LOG_ROOT}/gpt54_eval_npd_${RUN_STAMP}"
mkdir -p "$TOP_OUT"

declare -A RUN_DIRS=()
for ds in interioragent internscenes-gen scenesmith; do
    echo "=========================================="
    echo "=== dataset: $ds  (K=${NUM_VAR} × B=${NUM_REP})  model=$MODEL"
    echo "=========================================="
    MANIFEST="${DATA_DIR}/manifest_npd_${ds}.json"
    if [ ! -f "$MANIFEST" ]; then
        echo "ERROR: manifest missing: $MANIFEST" >&2; exit 1
    fi
    BEFORE=$(ls -dt ${LOG_ROOT}/${TASK}/${MODEL}/run_* 2>/dev/null | head -n1 || true)
    "$PYTHON" scripts/evaluate.py \
        --task "$TASK" --agent api --headless \
        --max_turns "$MAX_TURNS" --save_trajectories --log_dir "$LOG_ROOT" \
        env.manifest="$MANIFEST" \
        env.num_variations="$NUM_VAR" env.num_repeats="$NUM_REP" \
        env.difficulty=1 \
        env.camera_width="$CAM_RES" env.camera_height="$CAM_RES" \
        agent.model="$MODEL"
    AFTER=$(ls -dt ${LOG_ROOT}/${TASK}/${MODEL}/run_* 2>/dev/null | head -n1)
    if [ "$AFTER" = "$BEFORE" ]; then
        echo "ERROR: no new run_ directory for $ds" >&2; exit 1
    fi
    RUN_DIRS[$ds]="$AFTER"
    echo "=== $ds run: $AFTER"
    python3 tests_jingwen/generate_eval_website.py \
        --run-dir "$AFTER" --task "$TASK" --out-dir "${TOP_OUT}/${ds}"
done

python3 tests_jingwen/build_eval_index.py \
    --root "$TOP_OUT" --task "$TASK" --model-label "GPT-5.4 (Phase E NPD)" \
    --runs "interioragent=${RUN_DIRS[interioragent]}" \
           "internscenes-gen=${RUN_DIRS[internscenes-gen]}" \
           "scenesmith=${RUN_DIRS[scenesmith]}"

echo "=========================================="
echo "DONE"
echo "  Open: http://localhost:8889${TOP_OUT#/home/user}/index.html"
echo "=========================================="
