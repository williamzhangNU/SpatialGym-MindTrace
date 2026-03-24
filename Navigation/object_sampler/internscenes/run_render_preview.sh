#!/bin/bash
# Run render_scene_preview.py with Isaac Sim (GUI-friendly), same style as internscene_scene/run_test_internscene.sh.
# Usage (as user, with remote desktop):
#   cd /home/user/jingwen/SpatialGym/Navigation/object_sampler/internscenes
#   ./run_render_preview.sh
#   ./run_render_preview.sh --scene-id bedroom/10038
#   ./run_render_preview.sh --scene-path /path/to/scene.usd

set -euo pipefail
export OMNI_KIT_ALLOW_ROOT=1

if [ -z "${DISPLAY:-}" ]; then
    if [ -e /tmp/.X11-unix/X0 ]; then
        export DISPLAY=:0
    elif [ -e /tmp/.X11-unix/X1 ]; then
        export DISPLAY=:1
    else
        export DISPLAY=:0
    fi
    echo "DISPLAY was not set, using: $DISPLAY"
else
    echo "Using DISPLAY=$DISPLAY"
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ISAACSIM_DIR="${ISAACSIM_DIR:-/home/user/isaacsim}"

# Fail fast if outputs/ is not writable (e.g. repo files created by root).
OUT_DIR="$SCRIPT_DIR/outputs"
mkdir -p "$OUT_DIR"
if ! touch "$OUT_DIR/.write_test_$$" 2>/dev/null; then
    echo "ERROR: cannot write to $OUT_DIR"
    echo "Fix (run as root once): sudo chown -R \"\$USER:\$USER\" \"$SCRIPT_DIR\""
    exit 1
fi
rm -f "$OUT_DIR/.write_test_$$"

if [ ! -x "$ISAACSIM_DIR/python.sh" ]; then
    echo "ERROR: Isaac Sim python.sh not found at $ISAACSIM_DIR/python.sh"
    echo "Set ISAACSIM_DIR to your install."
    exit 1
fi

cd "$ISAACSIM_DIR"
exec ./python.sh "$SCRIPT_DIR/render_scene_preview.py" "$@"
