#!/usr/bin/env bash
# download.sh — fetch SpatialGym figural USD assets from HuggingFace,
# extract archives, and (re)build the per-task manifest.
#
# Assumes a Python environment with ``huggingface_hub`` is active
# (see ../setup_isaac.sh — runs this script under the ``spatial_gym`` conda env).
#
# Layout produced:
#   assets/data/figural/
#     ├── clevr_objects/       ← extracted from clevr_objects.tar.gz
#     ├── objaverse++/         ← extracted from objaverse++.tar.gz
#     ├── random_shapes/       ← extracted from random_shapes.tar.gz
#     ├── scenes/              ← extracted from scenes.tar.gz
#     └── manifest.json        ← merged manifest of every subdir
set -euo pipefail

ASSET_DIR="$(cd "$(dirname "$0")" && pwd)/data/figural"
GEN_MANIFEST="$(cd "$(dirname "$0")" && pwd)/utils/generate_manifest.py"
HF_REPO="spatialgym/assets"

mkdir -p "${ASSET_DIR}"
cd "${ASSET_DIR}"

echo "[download] Fetching ${HF_REPO} → ${ASSET_DIR}"
huggingface-cli download "${HF_REPO}" --repo-type dataset --local-dir .
[[ -d assets ]] && mv assets/* . && rmdir assets

for archive in clevr_objects.tar.gz "objaverse++.tar.gz" random_shapes.tar.gz scenes.tar.gz; do
  if [[ -f "${archive}" ]]; then
    echo "[download] Extracting ${archive}"
    tar xzf "${archive}"
  fi
done

echo "[download] Generating merged manifest.json"
dirs=()
for d in "${ASSET_DIR}"/*/; do
  [[ -d "$d" ]] && dirs+=("$d")
done
python "${GEN_MANIFEST}" "${dirs[@]}" --output "${ASSET_DIR}/manifest.json"

echo "[download] Quick-check: USD counts per subdir"
for d in "${dirs[@]}"; do
  n=$(find "$d" -maxdepth 1 -name '*.usd' | wc -l)
  printf "  %-40s %d usd files\n" "$(basename "$d")" "$n"
done

echo "[download] Done. Assets ready at ${ASSET_DIR}"
