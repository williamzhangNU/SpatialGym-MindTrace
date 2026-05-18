#!/bin/bash
# SpatialGym navigation — end-to-end preprocessing + runtime manifest.
#
# Runs two stages:
#   1. Per-scene pipeline (walkable_cells.json → visibility.json + fov_cells.json
#      + pair_candidates.json → camera_relocalization/pairs.json + walkable_grid.png)
#      via batch_precompute.py.
#   2. Runtime manifest generation at <data-dir>/manifest.json via
#      generate_camera_reloc_manifest.py (no min-pair filtering).
#
# Must run in a conda env with usd-core (pxr) installed — do not use the
# Isaac Sim env. See README.md for details.
#
# Usage:
#   ./run_preprocess.sh <data-dir> [batch_precompute.py flags...]
#
# Any flags after <data-dir> are forwarded to batch_precompute.py (e.g.
# --scene-workers, --force, --dataset-type). For manifest-level filtering
# (--min-d1 / --min-d2 / --min-d3), re-run generate_camera_reloc_manifest.py
# directly.

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <data-dir> [batch_precompute.py flags...]" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$1"
shift

if ! command -v conda &>/dev/null; then
    echo "ERROR: conda not found; activate an env with usd-core manually." >&2
    exit 1
fi
eval "$(conda shell.bash hook)"
conda activate spatial_gym

cd "$SCRIPT_DIR"

echo "[1/2] Preprocessing scenes under $DATA_DIR..."
python batch_precompute.py --data-dir "$DATA_DIR" "$@"

echo "[2/2] Generating runtime manifests..."
# One mixed manifest (all datasets) plus one per-dataset manifest — runs cannot
# mix datasets at runtime (global /World/ lights would contaminate neighbours),
# so single-dataset manifests are the typical entry point for benchmark runs.
python generate_camera_reloc_manifest.py --data-dir "$DATA_DIR" -o "$DATA_DIR/manifest.json"
for DS in interioragent internscenes-gen scenesmith; do
    python generate_camera_reloc_manifest.py \
        --data-dir "$DATA_DIR" --dataset-type "$DS" \
        -o "$DATA_DIR/manifest_${DS}.json" || true
done

echo "Done. Manifests written under $DATA_DIR/"
