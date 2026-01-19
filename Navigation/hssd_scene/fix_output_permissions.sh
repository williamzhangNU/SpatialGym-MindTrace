#!/bin/bash
# Fix permissions for output directory

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUTPUT_DIR="$SCRIPT_DIR/output"

echo "Fixing permissions for output directory: $OUTPUT_DIR"

chown -R user:users "$OUTPUT_DIR"
chmod -R u+rwX "$OUTPUT_DIR"

echo "✓ Permissions fixed!"

