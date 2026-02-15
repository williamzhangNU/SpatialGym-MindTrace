#!/bin/bash

# Download InternScenes dataset from Hugging Face
# 
# This script downloads the InternScenes dataset and organizes it to match
# the existing data structure in /home/user/jingwen/Data/scene_assets/
#
# Usage:
#   cd /home/user/jingwen/SpatialGym/Navigation/data_converter/datasets/internscenes
#   bash download_internscenes.sh [--layout-only]
#
# Options:
#   --layout-only    Only download Layout_info (small, ~few GB)
#                    Skip Asset_Library (large, ~1.3TB)
#
# Prerequisites:
#   - Hugging Face token with read access
#   - Sufficient disk space (see script comments for requirements)

set -e  # Exit on error

# Configuration
HF_TOKEN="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"
REPO_ID="InternRobotics/InternScenes"
REPO_TYPE="dataset"
BASE_DIR="/home/user/jingwen/Data/scene_assets"
TEMP_DIR="${BASE_DIR}/internscenes_dataset_temp"
FINAL_DIR="${BASE_DIR}/intern-scenes"

# Check if --layout-only flag is set
LAYOUT_ONLY=false
if [[ "$1" == "--layout-only" ]]; then
    LAYOUT_ONLY=true
    echo "=== Layout-only mode: Will only download Layout_info ==="
fi

echo "================================================================================"
echo "InternScenes Dataset Download Script"
echo "================================================================================"
echo "Base directory: ${BASE_DIR}"
echo "Temp directory: ${TEMP_DIR}"
echo "Final directory: ${FINAL_DIR}"
echo "Layout-only mode: ${LAYOUT_ONLY}"
echo ""

# Step 1: Install Hugging Face CLI (if not already installed)
echo "================================================================================"
echo "Step 1: Checking Hugging Face CLI installation"
echo "================================================================================"

if command -v hf &> /dev/null; then
    echo "✓ hf CLI found: $(which hf)"
    HF_CMD="hf"
elif [ -f "/root/.local/bin/hf" ]; then
    echo "✓ hf CLI found: /root/.local/bin/hf"
    HF_CMD="/root/.local/bin/hf"
else
    echo "Installing Hugging Face CLI..."
    curl -LsSf https://hf.co/cli/install.sh | bash
    
    # Reload shell configuration
    if [ -f ~/.bashrc ]; then
        source ~/.bashrc
    fi
    
    # Check installation
    if [ -f "/root/.local/bin/hf" ]; then
        HF_CMD="/root/.local/bin/hf"
        echo "✓ hf CLI installed: ${HF_CMD}"
    else
        echo "ERROR: Failed to install hf CLI"
        exit 1
    fi
fi

# Verify installation
${HF_CMD} --version
echo ""

# Step 2: Login to Hugging Face
echo "================================================================================"
echo "Step 2: Authenticating with Hugging Face"
echo "================================================================================"

${HF_CMD} auth login --token "${HF_TOKEN}" || {
    echo "WARNING: Login failed, but continuing (token might already be saved)"
}

# Verify authentication
echo "Checking authentication..."
${HF_CMD} env | grep -i token || echo "Token check completed"
echo ""

# Step 3: Check disk space
echo "================================================================================"
echo "Step 3: Checking disk space"
echo "================================================================================"

AVAILABLE_SPACE=$(df -BG "${BASE_DIR}" | tail -1 | awk '{print $4}' | sed 's/G//')
echo "Available space: ${AVAILABLE_SPACE}GB"

if [ "${LAYOUT_ONLY}" = false ]; then
    echo "WARNING: Full dataset download requires ~1.32TB"
    echo "Current available: ${AVAILABLE_SPACE}GB"
    if [ "${AVAILABLE_SPACE}" -lt 1500 ]; then
        echo "ERROR: Insufficient disk space for full download!"
        echo "Consider using --layout-only flag to download only Layout_info"
        exit 1
    fi
else
    echo "Layout-only mode: Requires ~5-10GB"
    if [ "${AVAILABLE_SPACE}" -lt 20 ]; then
        echo "ERROR: Insufficient disk space!"
        exit 1
    fi
fi
echo ""

# Step 4: Create directories
echo "================================================================================"
echo "Step 4: Creating directories"
echo "================================================================================"

mkdir -p "${TEMP_DIR}"
mkdir -p "${FINAL_DIR}"
echo "✓ Directories created"
echo ""

# Step 5: Download dataset
echo "================================================================================"
echo "Step 5: Downloading InternScenes dataset"
echo "================================================================================"

cd "${TEMP_DIR}"

if [ "${LAYOUT_ONLY}" = true ]; then
    echo "Downloading Layout_info only..."
    echo "This includes:"
    echo "  - Layout_info/scannet/ (ScanNet scene layouts)"
    echo "  - Layout_info/3rscan/ (3RScan scene layouts)"
    echo ""
    
    ${HF_CMD} download "${REPO_ID}" \
        --repo-type="${REPO_TYPE}" \
        --local-dir . \
        --include "Layout_info/**" \
        --include "InternScenes/data/Layout_info/**" \
        --include "*.json" \
        --include "*.md" \
        --include "*.txt" || {
        echo "ERROR: Download failed"
        exit 1
    }
else
    echo "Downloading FULL InternScenes dataset..."
    echo "This includes:"
    echo "  - Layout_info/ (scene layouts)"
    echo "  - InternScenes_Gen/Asset_Library/ (~1.3TB)"
    echo "  - All other dataset files"
    echo ""
    echo "WARNING: This will take a long time and requires ~1.32TB disk space!"
    echo ""
    
    ${HF_CMD} download "${REPO_ID}" \
        --repo-type="${REPO_TYPE}" \
        --local-dir . || {
        echo "ERROR: Download failed"
        exit 1
    }
fi

echo ""
echo "✓ Download completed"
echo ""

# Step 6: Organize downloaded files
echo "================================================================================"
echo "Step 6: Organizing downloaded files"
echo "================================================================================"

cd "${TEMP_DIR}"

# Check what was downloaded
echo "Downloaded structure:"
ls -la | head -10
echo ""

# Move Layout_info to correct location
if [ -d "Layout_info" ]; then
    echo "Moving Layout_info to ${FINAL_DIR}/Layout_info..."
    if [ -d "${FINAL_DIR}/Layout_info" ]; then
        echo "  Merging with existing Layout_info..."
        cp -r Layout_info/* "${FINAL_DIR}/Layout_info/"
    else
        cp -r Layout_info "${FINAL_DIR}/"
    fi
    echo "✓ Layout_info organized"
fi

# Move InternScenes/data/Layout_info if exists
if [ -d "InternScenes/data/Layout_info" ]; then
    echo "Moving InternScenes/data/Layout_info..."
    mkdir -p "${FINAL_DIR}/InternScenes/data"
    if [ -d "${FINAL_DIR}/InternScenes/data/Layout_info" ]; then
        echo "  Merging with existing Layout_info..."
        cp -r InternScenes/data/Layout_info/* "${FINAL_DIR}/InternScenes/data/Layout_info/"
    else
        cp -r InternScenes/data/Layout_info "${FINAL_DIR}/InternScenes/data/"
    fi
    echo "✓ InternScenes/data/Layout_info organized"
fi

# Move Asset_Library if downloaded (full mode)
if [ -d "InternScenes_Gen/Asset_Library" ] && [ "${LAYOUT_ONLY}" = false ]; then
    echo "Moving Asset_Library to ${FINAL_DIR}/InternScenes/data/asset_library..."
    mkdir -p "${FINAL_DIR}/InternScenes/data"
    if [ -d "${FINAL_DIR}/InternScenes/data/asset_library" ]; then
        echo "  WARNING: asset_library already exists, merging..."
        cp -r InternScenes_Gen/Asset_Library/* "${FINAL_DIR}/InternScenes/data/asset_library/"
    else
        mv InternScenes_Gen/Asset_Library "${FINAL_DIR}/InternScenes/data/asset_library"
    fi
    echo "✓ Asset_Library organized"
fi

# Move other InternScenes files (README, etc.)
if [ -d "InternScenes" ]; then
    echo "Moving other InternScenes files..."
    mkdir -p "${FINAL_DIR}/InternScenes"
    # Copy files that don't exist in final dir
    for item in InternScenes/*; do
        if [ -f "$item" ]; then
            filename=$(basename "$item")
            if [ ! -f "${FINAL_DIR}/InternScenes/${filename}" ]; then
                cp "$item" "${FINAL_DIR}/InternScenes/"
            fi
        fi
    done
    echo "✓ Other files organized"
fi

# Move root-level JSON files (like scene0000_00_assets.json)
for json_file in *.json; do
    if [ -f "$json_file" ]; then
        echo "Moving ${json_file}..."
        cp "$json_file" "${FINAL_DIR}/"
    fi
done

echo ""

# Step 7: Fix permissions
echo "================================================================================"
echo "Step 7: Fixing file permissions"
echo "================================================================================"

# Change ownership to user (if running as root)
if [ "$(id -u)" -eq 0 ]; then
    echo "Changing ownership to user:users..."
    chown -R user:users "${FINAL_DIR}" 2>/dev/null || {
        echo "WARNING: Could not change ownership (may need to run manually)"
    }
fi

# Set directory permissions
chmod -R 755 "${FINAL_DIR}" 2>/dev/null || {
    echo "WARNING: Could not set permissions (may need to run manually)"
}

echo "✓ Permissions fixed"
echo ""

# Step 8: Cleanup
echo "================================================================================"
echo "Step 8: Cleanup"
echo "================================================================================"

echo "Downloaded files are in: ${TEMP_DIR}"
echo "Organized files are in: ${FINAL_DIR}"
echo ""
echo "You can now:"
echo "  1. Verify the data structure:"
echo "     ls -la ${FINAL_DIR}/Layout_info/"
echo "     ls -la ${FINAL_DIR}/InternScenes/data/Layout_info/"
if [ "${LAYOUT_ONLY}" = false ]; then
    echo "     ls -la ${FINAL_DIR}/InternScenes/data/asset_library/"
fi
echo ""
echo "  2. Remove temporary download directory (after verification):"
echo "     rm -rf ${TEMP_DIR}"
echo ""

# Step 9: Summary
echo "================================================================================"
echo "Download Summary"
echo "================================================================================"
echo "Final directory size:"
du -sh "${FINAL_DIR}" 2>/dev/null || echo "Could not calculate size"
echo ""
echo "Key directories:"
if [ -d "${FINAL_DIR}/Layout_info" ]; then
    echo "  ✓ Layout_info: $(du -sh ${FINAL_DIR}/Layout_info 2>/dev/null | cut -f1)"
fi
if [ -d "${FINAL_DIR}/InternScenes/data/Layout_info" ]; then
    echo "  ✓ InternScenes/data/Layout_info: $(du -sh ${FINAL_DIR}/InternScenes/data/Layout_info 2>/dev/null | cut -f1)"
fi
if [ -d "${FINAL_DIR}/InternScenes/data/asset_library" ]; then
    echo "  ✓ InternScenes/data/asset_library: $(du -sh ${FINAL_DIR}/InternScenes/data/asset_library 2>/dev/null | cut -f1)"
fi
echo ""
echo "================================================================================"
echo "✓ Download and organization complete!"
echo "================================================================================"

