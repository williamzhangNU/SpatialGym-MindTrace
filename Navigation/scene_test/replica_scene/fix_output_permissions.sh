#!/bin/bash
# Fix permissions for output directory

OUTPUT_DIR="/home/user/jingwen/SpatialGym/Navigation/scene_test/replica_scene/output"

if [ -d "$OUTPUT_DIR" ]; then
    sudo chown -R user:users "$OUTPUT_DIR"
    sudo chmod -R u+rwX "$OUTPUT_DIR"
    echo "✓ Fixed permissions for $OUTPUT_DIR"
else
    echo "Creating $OUTPUT_DIR with correct permissions..."
    sudo mkdir -p "$OUTPUT_DIR"
    sudo chown -R user:users "$OUTPUT_DIR"
    sudo chmod -R u+rwX "$OUTPUT_DIR"
    echo "✓ Created and fixed permissions for $OUTPUT_DIR"
fi

