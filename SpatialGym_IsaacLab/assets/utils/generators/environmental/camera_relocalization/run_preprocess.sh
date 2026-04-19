#!/bin/bash
# ============================================================
# SpatialGym Navigation — Scene Preprocessing Pipeline
# ============================================================
#
# One-command preprocessing for all scene datasets.
# Generates per-scene: walkable_cells.json, difficulty_scores.json, walkable_grid.png
#
# Usage:
#   ./run_preprocess.sh /path/to/data
#   ./run_preprocess.sh /path/to/data --scene-workers 8 --force
#   ./run_preprocess.sh /path/to/data --dataset-type internscenes-gen
#
# Requirements:
#   - conda environment "spatial_gym" (has pxr for InteriorAgent mesh bbox)
#   - PIL/Pillow (for walkable_grid.png)
#
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ $# -lt 1 ]; then
    echo "Usage: $0 <data-dir> [--scene-workers N] [--force] [--dataset-type TYPE]"
    echo ""
    echo "Example:"
    echo "  $0 /path/to/data"
    echo "  $0 /path/to/data --scene-workers 8 --force"
    exit 1
fi

DATA_DIR="$1"
shift  # remaining args passed to batch_precompute.py

# Activate conda environment (try common locations)
if command -v conda &>/dev/null; then
    eval "$(conda shell.bash hook)"
elif [ -f "$HOME/miniconda3/bin/conda" ]; then
    eval "$("$HOME/miniconda3/bin/conda" shell.bash hook)"
else
    echo "ERROR: conda not found. Please activate the spatial_gym environment manually."
    exit 1
fi
conda activate spatial_gym

echo "============================================================"
echo "SpatialGym Navigation — Scene Preprocessing"
echo "============================================================"
echo "Data dir:    $DATA_DIR"
echo "Python:      $(which python) ($(python --version 2>&1))"
echo "pxr:         $(python -c 'from pxr import Usd; print("OK")' 2>&1)"
echo "============================================================"
echo ""

cd "$SCRIPT_DIR"
python batch_precompute.py --data-dir "$DATA_DIR" "$@"
