#!/usr/bin/env bash
# Full run: install PyYAML if needed, then list manipulands for each house under test_subset.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIST_PY="${SCRIPT_DIR}/list_manipulands_from_dmd.py"

# Default: your checked-in test_subset SceneSmith houses (override with env).
SCENES_ROOT="${SCENES_ROOT:-/home/user/jingwen/Data/test_subset/scenesmith/house}"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/outputs}"

if ! python3 -c "import yaml" 2>/dev/null; then
  echo "[info] Installing PyYAML for the current python3..."
  python3 -m pip install -q pyyaml
fi

mkdir -p "${OUT_DIR}"

echo "=== SceneSmith manipuland inventory (DMD-authoritative) ==="
echo "SCENES_ROOT=${SCENES_ROOT}"
echo ""

shopt -s nullglob
for scene_dir in "${SCENES_ROOT}"/scene_*; do
  [[ -d "${scene_dir}" ]] || continue
  sid="$(basename "${scene_dir}")"
  echo "----------------------------------------"
  echo "SCENE ${sid} — house.dmd.yaml"
  python3 "${LIST_PY}" \
    --scene-dir "${scene_dir}" \
    --output-json "${OUT_DIR}/${sid}_manipulands_house.json"

  echo ""
  echo "SCENE ${sid} — house_furniture_welded.dmd.yaml"
  python3 "${LIST_PY}" \
    --scene-dir "${scene_dir}" \
    --welded \
    --output-json "${OUT_DIR}/${sid}_manipulands_welded.json"
  echo ""
done

echo "Done. JSON reports under: ${OUT_DIR}"
