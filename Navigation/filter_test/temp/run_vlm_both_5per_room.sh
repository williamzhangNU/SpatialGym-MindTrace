#!/usr/bin/env bash
# [TEMP] Run OpenAI and Gemini for 5 scenes per room type.
# Output: filter_test/vlm_scores/openai/<room_type>/*.json and vlm_scores/gemini/<room_type>/*.json

set -e
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FILTER_TEST_DIR="$(cd "$THIS_DIR/.." && pwd)"
cd "$FILTER_TEST_DIR"

CONVERTED_ROOT="/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted"
ROOM_TYPES=(bathroom bedroom diningroom kitchen livingroom)
NUM_PER_ROOM=5
OPENAI_MODEL="gpt-4o"
GEMINI_MODEL="gemini-2.5-flash"

for room in "${ROOM_TYPES[@]}"; do
  SCENE_IDS=()
  for id in $(ls "$CONVERTED_ROOT/$room" 2>/dev/null | head -"$NUM_PER_ROOM"); do
    SCENE_IDS+=("$room/$id")
  done
  if [[ ${#SCENE_IDS[@]} -eq 0 ]]; then
    echo "[skip] No scenes for room_type=$room"
    continue
  fi
  echo "[run] room_type=$room scenes=${SCENE_IDS[*]}"

  echo "  -> OpenAI (vlm_scores/openai)"
  python3 internscenes/vlm_score_internscenes_gen.py \
    --converted-root "$CONVERTED_ROOT" \
    --room-type "$room" \
    --scene-ids "${SCENE_IDS[@]}" \
    --output-dir "$FILTER_TEST_DIR/vlm_scores/openai" \
    --provider openai \
    --model "$OPENAI_MODEL"

  echo "  -> Gemini (vlm_scores/gemini)"
  python3 internscenes/vlm_score_internscenes_gen.py \
    --converted-root "$CONVERTED_ROOT" \
    --room-type "$room" \
    --scene-ids "${SCENE_IDS[@]}" \
    --output-dir "$FILTER_TEST_DIR/vlm_scores/gemini" \
    --provider gemini \
    --model "$GEMINI_MODEL"
done

echo "[done] vlm_scores/openai and vlm_scores/gemini"
