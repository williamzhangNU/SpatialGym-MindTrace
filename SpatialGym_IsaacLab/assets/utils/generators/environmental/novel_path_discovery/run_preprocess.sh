#!/bin/bash
# SpatialGym Novel Path Discovery — NPD-specific preprocessing + manifest.
#
# NPD reuses the shared phase-1 outputs (visibility.json, fov_cells.json,
# pair_candidates.json) emitted by camera_relocalization/batch_precompute.py;
# this script only runs the NPD-specific phase-2 (waypoint k=1 demo + tier)
# and the manifest generator.
#
# Prerequisite: run camera_relocalization/run_preprocess.sh (or
# precompute_state_graph.py) first so phase-1 outputs exist. Scenes missing
# phase-1 outputs are skipped with a [SKIP] message.
#
# Must run in a conda env with usd-core (pxr) installed — not Isaac Sim's env.
#
# Usage:
#   ./run_preprocess.sh <data-dir>

set -euo pipefail

if [ $# -ne 1 ]; then
    echo "Usage: $0 <data-dir>" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$1"

if ! command -v conda &>/dev/null; then
    echo "ERROR: conda not found; activate an env with usd-core manually." >&2
    exit 1
fi
eval "$(conda shell.bash hook)"
conda activate spatial_gym

cd "$SCRIPT_DIR"

WORKERS="${WORKERS:-4}"
FAILURES=()

echo "[1/2] Running NPD phase-2 (waypoint k=1 demo gen) per scene under $DATA_DIR (workers=$WORKERS)..."
for DS in interioragent internscenes-gen scenesmith; do
    if ! python precompute_npd_demo.py --dataset-dir "$DATA_DIR" \
            --dataset-type "$DS" --workers "$WORKERS"; then
        FAILURES+=("phase-2:$DS")
    fi
done

# Stop before manifest gen if phase-2 had any failure — generating from a
# mix of fresh + stale pair files would produce an inconsistent manifest.
if [ ${#FAILURES[@]} -gt 0 ]; then
    echo
    echo "FAILED stages: ${FAILURES[*]}" >&2
    echo "Skipping manifest generation to avoid mixing stale + fresh pair files." >&2
    exit 1
fi

echo "[2/2] Generating runtime manifests..."
# One mixed manifest plus one per dataset — runs cannot mix datasets at runtime
# (global /World/ lights would contaminate neighbours), so single-dataset
# manifests are the typical entry point for benchmark runs.
if ! python generate_npd_manifest.py \
        --data-dir "$DATA_DIR" -o "$DATA_DIR/manifest_npd.json"; then
    FAILURES+=("manifest:mixed")
fi
for DS in interioragent internscenes-gen scenesmith; do
    if ! python generate_npd_manifest.py \
            --data-dir "$DATA_DIR" --dataset-type "$DS" \
            -o "$DATA_DIR/manifest_npd_${DS}.json"; then
        FAILURES+=("manifest:$DS")
    fi
done

if [ ${#FAILURES[@]} -gt 0 ]; then
    echo
    echo "FAILED stages: ${FAILURES[*]}" >&2
    exit 1
fi

echo "Done. Manifests written under $DATA_DIR/"
