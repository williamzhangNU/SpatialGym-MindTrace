#!/usr/bin/env bash
# run_smoke.sh — run smoke_test.py against each figural task in a fresh process.
#
# Each task spawns its own AppLauncher. Override the manifest with the env vars
# below, otherwise the defaults (figural pack downloaded by ``download.sh``) are used.
#
# Usage:  bash tests/run_smoke.sh            # all four figural tasks
#         bash tests/run_smoke.sh MentalRotation ActiveClosure   # subset
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

DEFAULT_MANIFEST="${MANIFEST:-assets/data/figural/manifest.json}"
SR_MANIFEST="${SR_MANIFEST:-assets/data/figural/spatial_relation/manifest.json}"

declare -A EXTRA_ARGS=(
  [MentalRotation]=""
  [ActiveClosure]="env.manifest=${DEFAULT_MANIFEST}"
  [PerspectiveTaking]="env.manifest=${DEFAULT_MANIFEST}"
  [SpatialRelation]="env.manifest=${SR_MANIFEST}"
)

# Default to all four if no args.
if [[ $# -eq 0 ]]; then
  set -- MentalRotation ActiveClosure PerspectiveTaking SpatialRelation
fi

for short in "$@"; do
  task="SpatialGym-${short}-v0"
  echo "============================================================"
  echo "[run_smoke] ${task}"
  echo "============================================================"
  python tests/smoke_test.py --task "${task}" --headless ${EXTRA_ARGS[$short]:-}
done

echo "[run_smoke] all tasks passed"
