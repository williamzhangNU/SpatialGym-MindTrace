#!/bin/bash

# Convert selected InternScenes room StructureMesh GLB files to USD using Blender.
# This follows the same style as convert_hssd_scenes.sh, but operates on the
# Layout_info/3rscan/.../StructureMesh/{ceiling,floor,wall}.glb folders.
#
# Usage (run as user, NOT root):
#   cd /home/user/jingwen/SpatialGym/Navigation/data_converter/datasets/internscenes
#   bash convert_internscenes_layout.sh
#
# Prerequisites:
#   - Blender installed and available as `blender`
#   - The InternScenes Layout_info tar already extracted to:
#       /home/user/jingwen/Data/scene_assets/intern-scenes/Layout_info/3rscan/<SCAN_ID>/
#   - The script scene_format_convert/glb2usd.py present in this folder (already used by HSSD).

set -e

INTERN_DIR="/home/user/jingwen/Data/scene_assets/intern-scenes"
LAYOUT_DIR="${INTERN_DIR}/Layout_info/3rscan"
OUT_DIR="${INTERN_DIR}/converted"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_CONVERTER_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONVERT_SCRIPT="${DATA_CONVERTER_DIR}/scene_format_convert/glb2usd.py"

# List of 3RScan room IDs to convert.
# For now we only convert one example room that you already extracted:
#   Layout_info/3rscan/02b33df9-be2b-2d54-9062-1253be3ce186
# You can add more IDs here later if needed.
SCAN_IDS=(
  "02b33df9-be2b-2d54-9062-1253be3ce186"
)

echo "Using Layout directory : ${LAYOUT_DIR}"
echo "Using output directory : ${OUT_DIR}"
echo "Using convert script   : ${CONVERT_SCRIPT}"
echo

if [ ! -f "${CONVERT_SCRIPT}" ]; then
  echo "ERROR: glb2usd.py not found at: ${CONVERT_SCRIPT}"
  exit 1
fi

for SCAN_ID in "${SCAN_IDS[@]}"; do
  STRUCT_MESH_DIR="${LAYOUT_DIR}/${SCAN_ID}/StructureMesh"
  TARGET_DIR="${OUT_DIR}/${SCAN_ID}"

  echo "------------------------------------------------------------"
  echo "Converting InternScenes room ${SCAN_ID}"
  echo "  GLB dir : ${STRUCT_MESH_DIR}"
  echo "  USD dir : ${TARGET_DIR}"

  if [ ! -d "${STRUCT_MESH_DIR}" ]; then
    echo "  ✗ StructureMesh directory not found, skipping: ${STRUCT_MESH_DIR}"
    continue
  fi

  mkdir -p "${TARGET_DIR}"

  # This will convert all .glb files under StructureMesh/ (ceiling/floor/wall)
  # into separate USD files under TARGET_DIR using Blender.
  blender -b -P "${CONVERT_SCRIPT}" -- "${STRUCT_MESH_DIR}" "${TARGET_DIR}"
done

echo "Done converting InternScenes Layout_info rooms."



