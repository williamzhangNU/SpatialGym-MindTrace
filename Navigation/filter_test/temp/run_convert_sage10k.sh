#!/bin/bash

# [TEMP] Batch convert SAGE-10k scenes into converted/*.usd + scene_composed.usda.
# Typical usage:
#   ./temp/run_convert_sage10k.sh --limit 100
#   ./temp/run_convert_sage10k.sh --start 100 --limit 100

set -e

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FILTER_TEST_DIR="$(cd "$THIS_DIR/.." && pwd)"

SCENES_ROOT="${SCENES_ROOT:-/home/user/jingwen/Data/scene_assets/SAGE-10k/scenes}"

cd "$FILTER_TEST_DIR"

python3 sage-10k/batch_convert_sage10k.py \
  --scenes-root "$SCENES_ROOT" \
  --skip-existing-usda \
  --skip-export-if-present \
  "$@"
