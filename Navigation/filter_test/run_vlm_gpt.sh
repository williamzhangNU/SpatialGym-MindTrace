#!/usr/bin/env bash
# [TEMP] VLM scoring with OpenAI (GPT). Edit the variables below and run from filter_test or temp.

set -e
FILTER_TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$FILTER_TEST_DIR"

# ---------- Edit these ----------
CONVERTED_ROOT="/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted"
# Option A: scene list JSON (under scene_lists/)
SCENE_LIST="$FILTER_TEST_DIR/scene_lists/internscenes/internscenes_gen_scenes_bedroom.json"
# Option B: or set scene ids + room type (leave SCENE_LIST empty to use this)
# SCENE_LIST=""
# ROOM_TYPE="bathroom"
# SCENE_IDS="bathroom/10000 bathroom/10001"

OUTPUT_DIR="$FILTER_TEST_DIR/vlm_scores/openai"
MODEL="gpt-4o"
# ---------- End edit ----------

ARGS=(
  --converted-root "$CONVERTED_ROOT"
  --output-dir "$OUTPUT_DIR"
  --provider openai
  --model "$MODEL"
)
if [[ -n "$SCENE_LIST" ]]; then
  ARGS+=(--scene-list "$SCENE_LIST")
else
  ARGS+=(--room-type "$ROOM_TYPE" --scene-ids $SCENE_IDS)
fi
exec python3 internscenes/vlm_score_internscenes_gen.py "${ARGS[@]}"
