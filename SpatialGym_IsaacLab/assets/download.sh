#!/usr/bin/env bash
# download.sh — fetch SpatialGym assets from HuggingFace.
#
# Usage:
#   bash assets/download.sh                              # figural (default; matches setup_isaac.sh)
#   bash assets/download.sh figural                      # figural USDs (spatialgym/assets)
#   bash assets/download.sh camera_relocalization        # nav scenes test_subset (bibabooo/SpatialGym-Nav)
#   bash assets/download.sh camera_relocalization --full # nav scenes full 311 GB
#   bash assets/download.sh all                          # figural + camera_relocalization test_subset
#
# Assumes a Python environment with ``huggingface_hub`` is active
# (see ../setup_isaac.sh — runs this script under the ``spatial_gym`` conda env).
# Camera Relocalization scenes may require ``huggingface-cli login`` once.
#
# Layouts produced:
#   assets/data/figural/                                            ← figural
#     ├── clevr_objects/  objaverse++/  random_shapes/  scenes/
#     └── manifest.json   (merged across subdirs)
#   assets/data/environmental/camera_relocalization/test_subset/    ← camera_relocalization
#     └── <scene>/walkable_cells.json, visibility.json, fov_cells.json,
#         pair_candidates.json, camera_relocalization/pairs.json, …
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="${SCRIPT_DIR}/data"
GEN_MANIFEST="${SCRIPT_DIR}/utils/generate_manifest.py"

download_figural() {
  local out="${DATA_DIR}/figural"
  mkdir -p "${out}"
  cd "${out}"

  echo "[figural] Fetching spatialgym/assets → ${out}"
  huggingface-cli download spatialgym/assets --repo-type dataset --local-dir .
  [[ -d assets ]] && mv assets/* . && rmdir assets

  for archive in clevr_objects.tar.gz "objaverse++.tar.gz" random_shapes.tar.gz scenes.tar.gz; do
    if [[ -f "${archive}" ]]; then
      echo "[figural] Extracting ${archive}"
      tar xzf "${archive}"
    fi
  done

  echo "[figural] Generating merged manifest.json"
  local dirs=()
  for d in "${out}"/*/; do
    [[ -d "$d" ]] && dirs+=("$d")
  done
  python "${GEN_MANIFEST}" "${dirs[@]}" --output "${out}/manifest.json"

  echo "[figural] Quick-check: USD counts per subdir"
  for d in "${dirs[@]}"; do
    n=$(find "$d" -maxdepth 1 -name '*.usd' | wc -l)
    printf "  %-40s %d usd files\n" "$(basename "$d")" "$n"
  done
  echo "[figural] Done. Assets ready at ${out}"
}

download_camera_relocalization() {
  local mode="${1:-test_subset}"
  local out="${DATA_DIR}/environmental/camera_relocalization"
  mkdir -p "${out}"
  cd "${out}"

  if [[ "${mode}" == "full" ]]; then
    echo "[camera_reloc] Fetching full 311 GB dataset → ${out}"
    huggingface-cli download bibabooo/SpatialGym-Nav --repo-type dataset --local-dir .
  else
    echo "[camera_reloc] Fetching test_subset → ${out}"
    huggingface-cli download bibabooo/SpatialGym-Nav --repo-type dataset --local-dir . \
      --include "test_subset.tar.gz"
    if [[ -f test_subset.tar.gz ]]; then
      echo "[camera_reloc] Extracting test_subset.tar.gz"
      tar -xzf test_subset.tar.gz --strip-components=1 -C .
      rm -f test_subset.tar.gz
    fi
  fi
  echo "[camera_reloc] Done. Scenes ready at ${out}"
  echo "[camera_reloc] If regenerating from raw geometry, run preprocessing:"
  echo "[camera_reloc]   utils/generators/environmental/camera_relocalization/run_preprocess.sh"
}

cmd="${1:-figural}"
shift || true

case "${cmd}" in
  figural)
    download_figural
    ;;
  camera_relocalization)
    full_flag="test_subset"
    [[ "${1:-}" == "--full" ]] && full_flag="full"
    download_camera_relocalization "${full_flag}"
    ;;
  all)
    download_figural
    download_camera_relocalization "test_subset"
    ;;
  -h|--help|help)
    sed -n '2,9p' "$0"
    ;;
  *)
    echo "Unknown command: ${cmd}" >&2
    echo "Usage: $0 {figural|camera_relocalization [--full]|all}" >&2
    exit 2
    ;;
esac
