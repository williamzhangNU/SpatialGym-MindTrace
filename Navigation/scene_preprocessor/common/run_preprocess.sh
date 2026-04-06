#!/bin/bash
# ============================================================
# SpatialGym Navigation — Scene Preprocessing Pipeline
# ============================================================
#
# One-command preprocessing for all scene datasets.
# Generates per-scene: walkable_cells.json, difficulty_scores.json, walkable_grid.png
#
# Usage:
#   # Process all scenes under a directory (auto-detect dataset types)
#   ./run_preprocess.sh /path/to/data
#
#   # With options
#   ./run_preprocess.sh /path/to/data --scene-workers 8 --force
#
#   # Specific dataset type only
#   ./run_preprocess.sh /path/to/data --dataset-type internscenes-gen
#
# Requirements:
#   - conda environment "spatialgym" (has pxr for InteriorAgent mesh bbox)
#   - PIL/Pillow (for walkable_grid.png)
#
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREPROCESS_DIR="$SCRIPT_DIR"

if [ $# -lt 1 ]; then
    echo "Usage: $0 <data-dir> [--scene-workers N] [--force] [--dataset-type TYPE]"
    echo ""
    echo "Example:"
    echo "  $0 /home/user/jingwen/Data/test_subset"
    echo "  $0 /home/user/jingwen/Data/test_subset --scene-workers 8 --force"
    exit 1
fi

DATA_DIR="$1"
shift  # remaining args passed to batch_precompute.py

# Activate conda environment
eval "$(/root/miniconda3/bin/conda shell.bash hook)"
conda activate spatialgym

echo "============================================================"
echo "SpatialGym Navigation — Scene Preprocessing"
echo "============================================================"
echo "Data dir:    $DATA_DIR"
echo "Python:      $(which python) ($(python --version 2>&1))"
echo "pxr:         $(python -c 'from pxr import Usd; print("OK")' 2>&1)"
echo "============================================================"
echo ""

cd "$PREPROCESS_DIR"
python batch_precompute.py --data-dir "$DATA_DIR" "$@"
