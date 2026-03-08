#!/bin/bash
# [TEMP] VLM scoring with Gemini: 100 diningroom scenes (full: binary + 6-dim).
# Run from filter_test: ./temp/run_vlm_gemini_diningroom_100.sh
# Use --missing-only to skip scenes that already have .json (retry raw_failed).

set -e
FILTER_TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$FILTER_TEST_DIR"

CONVERTED_ROOT="/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted"
SCENE_LIST="$FILTER_TEST_DIR/scene_lists/internscenes/internscenes_gen_scenes_diningroom_100.json"
OUTPUT_DIR="$FILTER_TEST_DIR/vlm_scores/gemini"
MODEL="gemini-2.5-flash"

exec python3 internscenes/vlm_score_internscenes_gen.py \
  --converted-root "$CONVERTED_ROOT" \
  --scene-list "$SCENE_LIST" \
  --output-dir "$OUTPUT_DIR" \
  --stage full \
  --provider gemini \
  --model "$MODEL" \
  "$@"
