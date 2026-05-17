#!/bin/bash
# Render NPD validate_pipeline sample first-person views (init / goal /
# waypoint, 1 per tier per scene) for each dataset.
#
# One Isaac Sim subprocess per dataset because lighting presets are
# dataset-wide (mixing them would contaminate /World/ lights). Output PNGs
# land under <out-dir>/{scene_id}_d{tier}_{role}.png and are picked up by
# build_validate_pipeline_npd.py on its next run.
#
# Usage:
#   ./run_render_validate_samples_npd.sh [data-dir] [out-dir]
# Defaults:
#   data-dir = /tmp/phaseBend/data
#   out-dir  = /home/user/jingwen/SpatialGym/logs/validate_pipeline_npd/assets

set -euo pipefail

DATA_DIR="${1:-/tmp/phaseBend/data}"
OUT_DIR="${2:-/home/user/jingwen/SpatialGym/logs/validate_pipeline_npd/assets}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

export ISAACLAB_PYTHONPATH="/root/IsaacLab/source/isaaclab:/root/IsaacLab/source/isaaclab_tasks:/root/IsaacLab/source/isaaclab_assets:/root/IsaacLab/source/isaaclab_rl"
export SPATIALGYM_PYTHONPATH="$REPO_ROOT/source/spatial_gym_core:$REPO_ROOT/source/spatial_gym_environmental:$REPO_ROOT/source/spatial_gym_figural"
export PYTHONPATH="${ISAACLAB_PYTHONPATH}:${SPATIALGYM_PYTHONPATH}:${PYTHONPATH:-}"

PYTHON=/home/user/isaacsim/python.sh
SCRIPT="$SCRIPT_DIR/render_validate_samples_npd.py"

mkdir -p "$OUT_DIR"

FAILURES=()
for DS in interioragent internscenes-gen scenesmith; do
    MANIFEST="$DATA_DIR/manifest_npd_${DS}.json"
    if [[ ! -f "$MANIFEST" ]]; then
        echo "[skip] $MANIFEST not found"
        continue
    fi
    echo "=========================================="
    echo "[render] $DS  ($MANIFEST)"
    echo "=========================================="
    if ! "$PYTHON" "$SCRIPT" --manifest "$MANIFEST" --out-dir "$OUT_DIR" \
            --headless --enable_cameras; then
        FAILURES+=("$DS")
    fi
done

if [ ${#FAILURES[@]} -gt 0 ]; then
    echo
    echo "FAILED datasets: ${FAILURES[*]}" >&2
    exit 1
fi

echo "Done. Renders written under $OUT_DIR"
