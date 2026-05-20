#!/bin/bash
# NPD text-only ablation driver.
#
# Runs V0/V1/V2 × {interioragent, internscenes-gen, scenesmith} × d{1,2,3}
# = 27 eval runs (K=2 scenes × B=1 each). Sequential — datasets/sims cannot run
# in parallel. Each run's trajectory dir is appended to runs_index.jsonl, which
# build_ablation_html.py consumes.
#
# Experimental — lives under tests_jingwen/, never shipped.
#
# Usage:
#   run_npd_variants.sh <manifest-dir> <log-root> [agent]
#     <manifest-dir>  dir holding manifest_npd_<ds>_ablation.json
#                     (produced by make_ablation_manifests.py)
#     <log-root>      trajectory log root
#     [agent]         "random" (smoke, default) | "api" (GPT-5.4 eval)

set -euo pipefail

MANIFEST_DIR="${1:?usage: $0 <manifest-dir> <log-root> [agent]}"
LOG_ROOT="${2:?usage: $0 <manifest-dir> <log-root> [agent]}"
AGENT="${3:-random}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

# Isaac Sim env setup (mirrors tests_jingwen/.../run_phaseE_*_npd.sh).
export ISAACLABROOT="${ISAACLABROOT:-$HOME/IsaacLab}"
export SGROOT="$REPO_ROOT"
export PYTHONPATH="${ISAACLABROOT}/source/isaaclab:${ISAACLABROOT}/source/isaaclab_tasks:${ISAACLABROOT}/source/isaaclab_assets:${ISAACLABROOT}/source/isaaclab_rl:${SGROOT}/source/spatial_gym_core:${SGROOT}/source/spatial_gym_environmental:${SGROOT}/source/spatial_gym_figural:${PYTHONPATH:-}"
PYTHON="${PYTHON:-/home/user/isaacsim/python.sh}"

# API keys (needed for --agent api).
if [ -f /home/user/api_keys.sh ]; then
  # shellcheck disable=SC1091
  source /home/user/api_keys.sh
fi
if [ "$AGENT" = "api" ] && [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "ERROR: OPENAI_API_KEY not set (needed for --agent api)" >&2
  exit 1
fi

TASK="SpatialGym-NovelPathDiscovery-v0"
MAX_TURNS=25
NUM_VAR=2
NUM_REP=1
CAM=384
MODEL="gpt-5.4"

mkdir -p "$LOG_ROOT"
INDEX="${LOG_ROOT}/runs_index.jsonl"
: > "$INDEX"

total=0
for variant in v0 v1 v2; do
  for ds in interioragent internscenes-gen scenesmith; do
    MANIFEST="${MANIFEST_DIR}/manifest_npd_${ds}_ablation.json"
    if [ ! -f "$MANIFEST" ]; then
      echo "[SKIP] missing $MANIFEST"
      continue
    fi
    for d in 1 2 3; do
      total=$((total + 1))
      echo ""
      echo "=========================================================="
      echo "[$total/27] variant=$variant  dataset=$ds  difficulty=d$d  agent=$AGENT"
      echo "=========================================================="

      BEFORE=$(ls -dt ${LOG_ROOT}/${TASK}/*/run_* 2>/dev/null | head -n1 || true)

      EXTRA_ARGS=()
      if [ "$AGENT" = "api" ]; then
        EXTRA_ARGS+=("agent.model=${MODEL}")
      fi

      # A single failed run must not abort the whole 27-run batch.
      if ! "$PYTHON" tests_jingwen/npd_variants/run_npd_variants.py \
        --task "$TASK" --agent "$AGENT" --variant "$variant" --headless \
        --max_turns "$MAX_TURNS" --save_trajectories \
        --log_image_envs "$NUM_VAR" --log_dir "$LOG_ROOT" \
        env.manifest="$MANIFEST" \
        env.num_variations="$NUM_VAR" env.num_repeats="$NUM_REP" \
        env.difficulty="$d" \
        env.camera_width="$CAM" env.camera_height="$CAM" \
        "${EXTRA_ARGS[@]}"; then
        echo "[FAIL] variant=$variant ds=$ds d=$d — run errored, skipping"
        continue
      fi

      AFTER=$(ls -dt ${LOG_ROOT}/${TASK}/*/run_* 2>/dev/null | head -n1)
      if [ -z "$AFTER" ] || [ "$AFTER" = "$BEFORE" ]; then
        echo "[WARN] no new run dir for variant=$variant ds=$ds d=$d"
      else
        echo "{\"variant\": \"$variant\", \"dataset\": \"$ds\", \"difficulty\": $d, \"run_dir\": \"$AFTER\"}" >> "$INDEX"
        echo "[$total/27] done -> $AFTER"
      fi
    done
  done
done

echo ""
echo "=========================================================="
echo "All runs done. Index: $INDEX"
echo "Build HTML:"
echo "  python tests_jingwen/npd_variants/build_ablation_html.py \\"
echo "      --index $INDEX --out-dir ${LOG_ROOT}/ablation_html"
echo "=========================================================="
