#!/bin/bash
# Step 1: Generate VLM scene list (exclude bad egocentric), clear old gemini scores.
# Step 2: Run VLM scoring (gemini, stage=full) on the new list.

set -e
FILTER_TEST="/home/user/jingwen/SpatialGym/Navigation/filter_test"
CONVERTED_ROOT="/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted"
SCENE_LIST="${FILTER_TEST}/scene_lists/internscenes/vlm_scenes_filtered.json"
GEMINI_OUT="${FILTER_TEST}/vlm_scores/gemini"

cd "$FILTER_TEST"

echo "[1/2] Generate scene list and clear old gemini scores..."
python3 temp/gen_vlm_scene_list.py

echo "[2/2] Run VLM scoring (gemini, full stage)..."
python3 internscenes/vlm_score_internscenes_gen.py \
  --scene-list "$SCENE_LIST" \
  --converted-root "$CONVERTED_ROOT" \
  --output-dir "$GEMINI_OUT" \
  --provider gemini \
  --stage full

echo "Done."
