#!/bin/bash
# Convert HM3D GLB scenes to USD format
# Similar to HSSD conversion process

RAW_DIR="/home/user/jingwen/Data/scene_assets/habitat-matterport-3dresearch/scenes/raw/hm3d-example-glb-v0.2"
CONVERTED_DIR="/home/user/jingwen/Data/scene_assets/habitat-matterport-3dresearch/scenes/converted"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_CONVERTER_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
GLB2USD_SCRIPT="${DATA_CONVERTER_DIR}/scene_format_convert/glb2usd.py"

# Create converted directory if it doesn't exist
mkdir -p "$CONVERTED_DIR"

# Check if raw directory exists
if [ ! -d "$RAW_DIR" ]; then
    echo "ERROR: Raw directory not found: $RAW_DIR"
    echo "Please ensure HM3D example data is extracted to the raw directory."
    exit 1
fi

# Check if glb2usd script exists
if [ ! -f "$GLB2USD_SCRIPT" ]; then
    echo "ERROR: Conversion script not found: $GLB2USD_SCRIPT"
    exit 1
fi

# Find all GLB files in the raw directory
GLB_FILES=$(find "$RAW_DIR" -name "*.glb" -type f)

if [ -z "$GLB_FILES" ]; then
    echo "ERROR: No GLB files found in $RAW_DIR"
    exit 1
fi

echo "Found $(echo "$GLB_FILES" | wc -l) GLB files to convert"
echo "Raw directory: $RAW_DIR"
echo "Output directory: $CONVERTED_DIR"
echo ""

# Convert each GLB file
for glb_file in $GLB_FILES; do
    # Extract scene ID from path (e.g., 00337-CFVBbU9Rsyb from .../00337-CFVBbU9Rsyb/CFVBbU9Rsyb.glb)
    scene_dir=$(dirname "$glb_file")
    scene_id=$(basename "$scene_dir")
    
    echo "=========================================="
    echo "Converting scene: $scene_id"
    echo "Input: $glb_file"
    
    # Create output directory for this scene
    output_scene_dir="$CONVERTED_DIR/$scene_id"
    mkdir -p "$output_scene_dir"
    
    echo "Output: $output_scene_dir"
    echo ""
    
    # Convert using Blender (use full path to ensure it's found)
    /usr/bin/blender -b -P "$GLB2USD_SCRIPT" -- "$glb_file" "$output_scene_dir"
    
    if [ $? -eq 0 ]; then
        echo "✓ Successfully converted: $scene_id"
        echo "  Output size: $(du -sh "$output_scene_dir" 2>/dev/null | cut -f1)"
    else
        echo "✗ Failed to convert: $scene_id"
    fi
    echo ""
done

echo "=========================================="
echo "Conversion complete!"
echo "Converted scenes: $CONVERTED_DIR"
echo ""
echo "Total disk usage:"
df -h / | tail -1

