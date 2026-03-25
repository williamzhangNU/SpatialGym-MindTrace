#!/bin/bash
set -euo pipefail

export OMNI_KIT_ALLOW_ROOT=1

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ISAACSIM_DIR="${ISAACSIM_DIR:-/home/user/isaacsim}"

OUT_DIR="$SCRIPT_DIR/outputs/objects"
mkdir -p "$OUT_DIR"
if ! touch "$OUT_DIR/.write_test_$$" 2>/dev/null; then
  echo "ERROR: cannot write to $OUT_DIR"
  echo "Fix (run as root once): sudo chown -R \"$USER:$USER\" \"$SCRIPT_DIR\""
  exit 1
fi
rm -f "$OUT_DIR/.write_test_$$"

if [ ! -x "$ISAACSIM_DIR/python.sh" ]; then
  echo "ERROR: Isaac Sim python.sh not found at $ISAACSIM_DIR/python.sh"
  exit 1
fi

cd "$ISAACSIM_DIR"
exec ./python.sh "$SCRIPT_DIR/render_sampleable_objects_montage.py" --headless "$@"

