#!/bin/bash

# [TEMP] Batch headless render for SAGE-10k scenes that already have scene_composed.usda.
# Run this as user if the scene folders should be writable by user.

set -e

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FILTER_TEST_DIR="$(cd "$THIS_DIR/.." && pwd)"

SCENES_ROOT="${SCENES_ROOT:-/home/user/jingwen/Data/scene_assets/SAGE-10k/scenes}"

cd "$FILTER_TEST_DIR"

python3 sage-10k/batch_render_sage10k.py \
  --scenes-root "$SCENES_ROOT" \
  --skip-existing-renders \
  "$@"
