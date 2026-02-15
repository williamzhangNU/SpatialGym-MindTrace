#!/bin/bash

# Convert selected HSSD GLB scenes to USD using Blender.
# This uses the existing glb2usd.py script under scene_format_convert/.

set -e

HSSD_DIR="/home/user/jingwen/Data/scene_assets/hssd-scenes"
GLB_DIR="${HSSD_DIR}/scenes"
OUT_DIR="${HSSD_DIR}/converted"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_CONVERTER_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONVERT_SCRIPT="${DATA_CONVERTER_DIR}/scene_format_convert/glb2usd.py"

# List of scene IDs to convert (you can extend this list later)
SCENE_IDS=(
  "102343992"
  "102344022"
)

echo "Using GLB directory    : ${GLB_DIR}"
echo "Using output directory : ${OUT_DIR}"
echo "Using convert script   : ${CONVERT_SCRIPT}"
echo

if [ ! -f "${CONVERT_SCRIPT}" ]; then
  echo "ERROR: glb2usd.py not found at: ${CONVERT_SCRIPT}"
  exit 1
fi

for SCENE_ID in "${SCENE_IDS[@]}"; do
  GLB_PATH="${GLB_DIR}/${SCENE_ID}.glb"
  TARGET_DIR="${OUT_DIR}/${SCENE_ID}"

  echo "------------------------------------------------------------"
  echo "Converting scene ${SCENE_ID}"
  echo "  GLB : ${GLB_PATH}"
  echo "  USD : ${TARGET_DIR}/${SCENE_ID}.usd"

  if [ ! -f "${GLB_PATH}" ]; then
    echo "  ✗ GLB file not found, skipping: ${GLB_PATH}"
    continue
  fi

  mkdir -p "${TARGET_DIR}"

  blender -b -P "${CONVERT_SCRIPT}" -- "${GLB_PATH}" "${TARGET_DIR}"
done

echo "Done converting HSSD scenes."


