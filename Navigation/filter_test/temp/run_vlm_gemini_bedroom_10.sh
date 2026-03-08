#!/bin/bash
# [TEMP] VLM scoring with Gemini: 10 bedroom scenes (full: binary + 6-dim).
# Run from filter_test: ./temp/run_vlm_gemini_bedroom_10.sh

set -e
FILTER_TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$FILTER_TEST_DIR"

CONVERTED_ROOT="/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted"
OUTPUT_DIR="$FILTER_TEST_DIR/vlm_scores/gemini"
MODEL="gemini-2.5-flash"

# To re-run only missing/failed JSONs:
#   ./temp/run_vlm_gemini_bedroom_10.sh --missing-only

# Bedroom scenes to score
SCENES=(
  "bedroom/10000"
  "bedroom/10001"
  "bedroom/10002"
  "bedroom/10003"
  "bedroom/10004"
  "bedroom/10005"
  "bedroom/10007"
  "bedroom/10008"
  "bedroom/10009"
  "bedroom/10010"
)

exec python3 internscenes/vlm_score_internscenes_gen.py \
  --converted-root "$CONVERTED_ROOT" \
  --output-dir "$OUTPUT_DIR" \
  --stage full \
  --provider gemini \
  --model "$MODEL" \
  --scene-ids "${SCENES[@]}" \
  --room-type bedroom \
  "$@"

