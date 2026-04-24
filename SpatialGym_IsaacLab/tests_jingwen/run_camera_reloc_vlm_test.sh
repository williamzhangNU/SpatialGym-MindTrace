#!/usr/bin/env bash
# Camera Relocalization — quick VLM eval on a few test_subset scenes.
#
# Usage:
#   bash run_camera_reloc_vlm_test.sh                          # defaults below
#   bash run_camera_reloc_vlm_test.sh [manifest] [model] [num_variations] [max_turns]
#
# Examples:
#   bash run_camera_reloc_vlm_test.sh /home/user/jingwen/Data/manifest_test_intern.json gpt-4o 2 5
#   bash run_camera_reloc_vlm_test.sh /home/user/jingwen/Data/manifest.json gpt-4.5-preview 3 10

set -e
# conda activate spatial_gym

# ── Paths ──────────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ISAACLABROOT="$HOME/IsaacLab"
SGROOT="$(cd "$SCRIPT_DIR/../.." && pwd)/SpatialGym_IsaacLab"

# ── API key (env override wins; fallback to /home/user/openai_api.txt) ─────────
if [ -z "${OPENAI_API_KEY:-}" ]; then
    if [ -f /home/user/openai_api.txt ]; then
        export OPENAI_API_KEY="$(tr -d '[:space:]' < /home/user/openai_api.txt)"
    else
        echo "ERROR: OPENAI_API_KEY not set and /home/user/openai_api.txt missing" >&2
        exit 1
    fi
fi

# ── PYTHONPATH ─────────────────────────────────────────────────────────────────
export PYTHONPATH="\
$ISAACLABROOT/source/isaaclab:\
$ISAACLABROOT/source/isaaclab_tasks:\
$SGROOT/source/spatial_gym_core:\
$SGROOT/source/spatial_gym_figural:\
$SGROOT/source/spatial_gym_environmental"

# ── Args (with defaults) ───────────────────────────────────────────────────────
MANIFEST="${1:-/home/user/jingwen/Data/manifest_test_mixed.json}"
MODEL="${2:-gpt-5.4}"
NUM_VARIATIONS="${3:-3}"
MAX_TURNS="${4:-30}"

LOG_TMP="$(mktemp /tmp/camera_reloc_eval_XXXX.log)"

echo "=== Camera Relocalization VLM Test ==="
echo "  Manifest      : $MANIFEST"
echo "  Model         : $MODEL"
echo "  Num variations: $NUM_VARIATIONS"
echo "  Max turns     : $MAX_TURNS"
echo ""

cd "$(dirname "$SGROOT")"   # cd to /home/user/jingwen/SpatialGym

# ── Run evaluation ─────────────────────────────────────────────────────────────
/home/user/isaacsim/python.sh "$SGROOT/scripts/evaluate.py" \
  --task SpatialGym-CameraReloc-v0 \
  --agent api \
  --headless \
  --save_trajectories \
  --log_image_envs "$NUM_VARIATIONS" \
  --max_turns "$MAX_TURNS" \
  "env.manifest=$MANIFEST" \
  "env.difficulty=1" \
  "env.num_variations=$NUM_VARIATIONS" \
  "agent.model=$MODEL" \
  2>&1 | tee "$LOG_TMP"

# ── Extract run directory ──────────────────────────────────────────────────────
RUN_DIR=$(grep -o "Trajectories saved to: .*" "$LOG_TMP" | tail -1 | awk '{print $NF}')
if [ -z "$RUN_DIR" ]; then
  echo ""
  echo "ERROR: could not find run dir in eval output. Check $LOG_TMP"
  exit 1
fi

echo ""
echo "Run dir: $RUN_DIR"

# ── Generate website ───────────────────────────────────────────────────────────
python3 "$SCRIPT_DIR/generate_eval_website.py" --run-dir "$RUN_DIR"

REL="${RUN_DIR#/home/user/}"
echo ""
echo "=== Done. Open in browser ==="
echo "http://localhost:8889/$REL/website/index.html"
