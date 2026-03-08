#!/usr/bin/env bash
# [TEMP] VLM scoring with Google Gemini. Edit the variables below and run from filter_test or temp.
# Requires: GEMINI_API_KEY or GOOGLE_API_KEY in .env or environment.

set -e
FILTER_TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$FILTER_TEST_DIR"

# ---------- Edit these ----------
CONVERTED_ROOT="/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted"
# Option A: scene list JSON (under scene_lists/)
SCENE_LIST="$FILTER_TEST_DIR/scene_lists/internscenes/internscenes_gen_scenes_bedroom.json"
# Option B: or set scene ids + room type (leave SCENE_LIST empty to use this)
# SCENE_LIST=""
# ROOM_TYPE="bedroom"
# SCENE_IDS="bedroom/10001"

OUTPUT_DIR="$FILTER_TEST_DIR/vlm_scores/gemini"
MODEL="gemini-2.5-flash"
# ---------- End edit ----------

ARGS=(
  --converted-root "$CONVERTED_ROOT"
  --output-dir "$OUTPUT_DIR"
  --provider gemini
  --model "$MODEL"
)
if [[ -n "$SCENE_LIST" ]]; then
  ARGS+=(--scene-list "$SCENE_LIST")
else
  ARGS+=(--room-type "$ROOM_TYPE" --scene-ids $SCENE_IDS)
fi
exec python3 internscenes/vlm_score_internscenes_gen.py "${ARGS[@]}"
