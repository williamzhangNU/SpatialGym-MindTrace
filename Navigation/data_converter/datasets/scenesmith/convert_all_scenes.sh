#!/bin/bash
# Batch convert all SceneSmith scenes to USD format

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SCENESMITH_DATA_DIR="${SCENESMITH_DATA_DIR:-/home/user/jingwen/Data/scene_assets/scenesmith/data}"

echo "=========================================="
echo "SceneSmith Batch Conversion to USD"
echo "=========================================="
echo "Data directory: $SCENESMITH_DATA_DIR"
echo ""

# Check if data directory exists
if [ ! -d "$SCENESMITH_DATA_DIR" ]; then
    echo "ERROR: SceneSmith data directory not found: $SCENESMITH_DATA_DIR"
    echo "Please set SCENESMITH_DATA_DIR environment variable or modify this script."
    exit 1
fi

# Activate SceneSmith virtual environment if available
SCENESMITH_DIR="/home/user/jingwen/Data/scene_assets/scenesmith"
if [ -d "$SCENESMITH_DIR/.venv" ]; then
    echo "Activating SceneSmith virtual environment..."
    source "$SCENESMITH_DIR/.venv/bin/activate"
    echo "✓ SceneSmith venv activated"
fi

# Activate conda environment if available (for other dependencies)
if command -v conda &> /dev/null; then
    echo "Activating conda environment: spatiallego"
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate spatiallego || echo "WARNING: Could not activate spatiallego environment"
fi

# Convert House scenes
if [ -d "$SCENESMITH_DATA_DIR/House" ]; then
    echo ""
    echo "=========================================="
    echo "Converting House scenes..."
    echo "=========================================="
    python "$SCRIPT_DIR/convert_scenesmith_to_usd.py" \
        "$SCENESMITH_DATA_DIR/House" \
        --recursive \
        --skip-if-exists
fi

# Convert Room scenes
if [ -d "$SCENESMITH_DATA_DIR/Room" ]; then
    echo ""
    echo "=========================================="
    echo "Converting Room scenes..."
    echo "=========================================="
    python "$SCRIPT_DIR/convert_scenesmith_to_usd.py" \
        "$SCENESMITH_DATA_DIR/Room" \
        --recursive \
        --skip-if-exists
fi

echo ""
echo "=========================================="
echo "Batch conversion complete!"
echo "=========================================="

