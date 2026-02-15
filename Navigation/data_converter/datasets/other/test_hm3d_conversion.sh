#!/bin/bash
# Quick test: Convert one HM3D scene to verify the process

RAW_DIR="/home/user/jingwen/Data/scene_assets/habitat-matterport-3dresearch/scenes/raw/hm3d-example-glb-v0.2"
CONVERTED_DIR="/home/user/jingwen/Data/scene_assets/habitat-matterport-3dresearch/scenes/converted"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_CONVERTER_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
GLB2USD_SCRIPT="${DATA_CONVERTER_DIR}/scene_format_convert/glb2usd.py"

# Get the first scene
FIRST_SCENE=$(find "$RAW_DIR" -name "*.glb" -type f | head -1)

if [ -z "$FIRST_SCENE" ]; then
    echo "ERROR: No GLB files found"
    exit 1
fi

scene_dir=$(dirname "$FIRST_SCENE")
scene_id=$(basename "$scene_dir")

echo "Testing conversion of scene: $scene_id"
echo "Input: $FIRST_SCENE"

output_scene_dir="$CONVERTED_DIR/$scene_id"
mkdir -p "$output_scene_dir"

blender -b -P "$GLB2USD_SCRIPT" -- "$FIRST_SCENE" "$output_scene_dir"

echo "Conversion test complete. Output: $output_scene_dir"
ls -lh "$output_scene_dir" 2>/dev/null || echo "No output found"
