#!/bin/bash
# [TEMP] Render only scenes that already have composed_scene.usd in Converted.
# No convert step; discovers all existing USD under Converted and runs Isaac render for each.
# Run from anywhere; script cd's to filter_test to invoke batch_render_internscenes_gen.py.

set -e
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FILTER_TEST_DIR="$(cd "$THIS_DIR/.." && pwd)"
cd "$FILTER_TEST_DIR"

CONVERTED_ROOT="${CONVERTED_ROOT:-/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted}"

python3 internscenes/batch_render_internscenes_gen.py \
  --converted-root "$CONVERTED_ROOT" \
  --only-render-existing \
  --skip-existing-renders
