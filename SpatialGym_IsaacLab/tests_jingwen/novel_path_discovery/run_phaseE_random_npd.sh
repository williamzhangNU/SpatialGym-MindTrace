#!/bin/bash
# Phase E NPD random-agent smoke — 3 datasets sequential (one Isaac Sim process
# each; lighting presets collide if mixed).
#
# K=2 × B=2 per dataset = 4 envs × 25 turns max each. Mirrors CR
# ``run_phaseBend_gpt54.sh`` shape but uses RandomProxyAgent (no API cost).
#
# **Framework integration**: each ``evaluate.py`` invocation IS the canonical
# eval entry — same path the senior's TODO.md §2.0 / §2.5 expects. This
# wrapper only adds (a) 3-dataset batching + (b) ``generate_eval_website.py``
# HTML viewer post-run. Smokes can also be invoked individually per
# ``doc/tasks/novel-path-discovery.md`` (Phase E doc).
#
# Usage:
#   ./run_phaseE_random_npd.sh <data-dir> <log-root>
# e.g.
#   ./run_phaseE_random_npd.sh /tmp/phaseBend/data /home/user/jingwen/SpatialGym/logs

set -euo pipefail
cd "$(dirname "$0")/../.."

DATA_DIR="${1:?missing <data-dir>}"
LOG_ROOT="${2:?missing <log-root>}"

export ISAACLABROOT="$HOME/IsaacLab"
export SGROOT="$(pwd)"
export PYTHONPATH="${ISAACLABROOT}/source/isaaclab:${ISAACLABROOT}/source/isaaclab_tasks:${ISAACLABROOT}/source/isaaclab_assets:${ISAACLABROOT}/source/isaaclab_rl:${SGROOT}/source/spatial_gym_core:${SGROOT}/source/spatial_gym_environmental:${SGROOT}/source/spatial_gym_figural:${PYTHONPATH:-}"

PYTHON=/home/user/isaacsim/python.sh
TASK=SpatialGym-NovelPathDiscovery-v0
# NPD-lock: orchestrator turn cap = 25 (§4.5; Opus B1 lock). Framework default
# is 10, so we MUST set it explicitly here.
MAX_TURNS=25
CAM_RES=384
NUM_VAR=2
NUM_REP=2

RUN_STAMP=$(date +%Y%m%d_%H%M%S)
TOP_OUT="${LOG_ROOT}/random_eval_npd_${RUN_STAMP}"
mkdir -p "$TOP_OUT"

declare -A RUN_DIRS=()
for ds in interioragent internscenes-gen scenesmith; do
    echo "=========================================="
    echo "=== dataset: $ds  (K=${NUM_VAR} × B=${NUM_REP})"
    echo "=========================================="
    MANIFEST="${DATA_DIR}/manifest_npd_${ds}.json"
    if [ ! -f "$MANIFEST" ]; then
        echo "ERROR: manifest missing: $MANIFEST" >&2; exit 1
    fi
    BEFORE=$(ls -dt ${LOG_ROOT}/${TASK}/random/run_* 2>/dev/null | head -n1 || true)
    "$PYTHON" scripts/evaluate.py \
        --task "$TASK" --agent random --headless \
        --max_turns "$MAX_TURNS" --save_trajectories \
        --log_image_envs 4 --log_dir "$LOG_ROOT" \
        env.manifest="$MANIFEST" \
        env.num_variations="$NUM_VAR" env.num_repeats="$NUM_REP" \
        env.difficulty=1 \
        env.camera_width="$CAM_RES" env.camera_height="$CAM_RES"
    AFTER=$(ls -dt ${LOG_ROOT}/${TASK}/random/run_* 2>/dev/null | head -n1)
    if [ "$AFTER" = "$BEFORE" ]; then
        echo "ERROR: no new run_ directory for $ds" >&2; exit 1
    fi
    RUN_DIRS[$ds]="$AFTER"
    echo "=== $ds run: $AFTER"
    python3 tests_jingwen/generate_eval_website.py \
        --run-dir "$AFTER" --task "$TASK" --out-dir "${TOP_OUT}/${ds}"
done

python3 tests_jingwen/build_eval_index.py \
    --root "$TOP_OUT" --task "$TASK" --model-label "Random (Phase E NPD)" \
    --runs "interioragent=${RUN_DIRS[interioragent]}" \
           "internscenes-gen=${RUN_DIRS[internscenes-gen]}" \
           "scenesmith=${RUN_DIRS[scenesmith]}"

echo "=========================================="
echo "DONE"
echo "  Open: http://localhost:8889${TOP_OUT#/home/user}/index.html"
echo "=========================================="
