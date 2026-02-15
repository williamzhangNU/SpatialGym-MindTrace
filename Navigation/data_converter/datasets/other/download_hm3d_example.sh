#!/bin/bash
# Convert HM3D example GLB scenes to USD format
# Note: This script assumes you have already manually downloaded and extracted
# the HM3D example data to: /home/user/jingwen/Data/scene_assets/habitat-matterport-3dresearch/scenes/raw/

# This script calls the conversion script
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CONVERT_SCRIPT="$SCRIPT_DIR/convert_hm3d_scenes.sh"

if [ ! -f "$CONVERT_SCRIPT" ]; then
    echo "ERROR: Conversion script not found: $CONVERT_SCRIPT"
    exit 1
fi

echo "This script will convert HM3D GLB scenes to USD format."
echo "Raw data location: /home/user/jingwen/Data/scene_assets/habitat-matterport-3dresearch/scenes/raw/hm3d-example-glb-v0.2"
echo "Output location: /home/user/jingwen/Data/scene_assets/habitat-matterport-3dresearch/scenes/converted"
echo ""
echo "Running conversion script..."
echo ""

bash "$CONVERT_SCRIPT"
