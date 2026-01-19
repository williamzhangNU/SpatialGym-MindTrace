#!/bin/bash
# Download specific HSSD test scenes using git lfs

HSSD_DIR="/home/user/jingwen/Data/scene_assets/hssd-scenes"

# Test scene IDs (change these as needed)
TEST_SCENES=(
    "scenes/102343992.glb"
    "scenes/102344022.glb"
    "scenes/102344049.glb"
)

cd "$HSSD_DIR" || exit 1

echo "Downloading ${#TEST_SCENES[@]} test scenes..."

for scene in "${TEST_SCENES[@]}"; do
    echo "Downloading: $scene"
    git lfs pull --include="$scene"
    if [ $? -eq 0 ]; then
        echo "✓ Successfully downloaded: $scene"
    else
        echo "✗ Failed to download: $scene"
    fi
done

echo "Download complete!"
df -h / | tail -1
