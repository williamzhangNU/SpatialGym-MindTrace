#!/bin/bash
# Render every table / desk asset from all three scene datasets, then build the
# browsable HTML page.
#
# Experimental — lives under tests_jingwen/, never shipped.
#
# Usage:
#   run_render_tables.sh [extra args forwarded to render_tables.py]
#     e.g. run_render_tables.sh --limit 4        (quick smoke test)
#          run_render_tables.sh --res 1024

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

# Isaac Sim env setup (mirrors tests_jingwen/npd_variants/run_npd_variants.sh).
export ISAACLABROOT="${ISAACLABROOT:-$HOME/IsaacLab}"
export SGROOT="$REPO_ROOT"
export PYTHONPATH="${ISAACLABROOT}/source/isaaclab:${ISAACLABROOT}/source/isaaclab_tasks:${ISAACLABROOT}/source/isaaclab_assets:${ISAACLABROOT}/source/isaaclab_rl:${SGROOT}/source/spatial_gym_core:${SGROOT}/source/spatial_gym_environmental:${SGROOT}/source/spatial_gym_figural:${PYTHONPATH:-}"
PYTHON="${PYTHON:-/home/user/isaacsim/python.sh}"

OUT_DIR="$SCRIPT_DIR/outputs/tables"

echo "[run_render_tables] rendering tables -> $OUT_DIR"
"$PYTHON" "$SCRIPT_DIR/render_tables.py" --headless --out-dir "$OUT_DIR" "$@"

echo "[run_render_tables] building HTML"
python3 "$SCRIPT_DIR/build_tables_html.py" --out-dir "$OUT_DIR"

echo "[run_render_tables] done"
