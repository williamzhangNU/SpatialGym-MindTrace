#!/bin/bash
# [TEMP] VLM scoring with Gemini: livingroom 15 + diningroom 15, model gemini-3-flash.
# Run from filter_test: ./temp/run_vlm_gemini_living_dining_15.sh

set -e
FILTER_TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$FILTER_TEST_DIR"

CONVERTED_ROOT="/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted"
SCENE_LIST="$FILTER_TEST_DIR/scene_lists/internscenes/internscenes_gen_scenes_living_dining_15each.json"
OUTPUT_DIR="$FILTER_TEST_DIR/vlm_scores/gemini"
# MODEL="gemini-3-flash-preview"
MODEL="gemini-2.5-flash"

# To re-run only missing/failed: ./temp/run_vlm_gemini_living_dining_15.sh --missing-only
exec python3 internscenes/vlm_score_internscenes_gen.py \
  --converted-root "$CONVERTED_ROOT" \
  --scene-list "$SCENE_LIST" \
  --output-dir "$OUTPUT_DIR" \
  --stage full \
  --provider gemini \
  --model "$MODEL" \
  "$@"
