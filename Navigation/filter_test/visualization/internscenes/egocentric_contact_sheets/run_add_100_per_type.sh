#!/bin/bash
# Run one of these in each of 3 terminals. Each adds 100 scenes for ONE room type only.
# Usage: ./run_add_100_per_type.sh bedroom   (or diningroom, or livingroom)

set -e
ROOM_TYPE=${1:?Usage: ./run_add_100_per_type.sh bedroom|diningroom|livingroom}

cd /home/user/jingwen/SpatialGym/Navigation/filter_test

# Requires conda internscenes (for trimesh in compose)
# conda activate internscenes

python3 internscenes/batch_render_internscenes_gen.py \
  --add-scenes-per-type 100 \
  --room-types "$ROOM_TYPE" \
  --layout-info-root /home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Layout_info \
  --asset-library-root /home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Asset_Library \
  --converted-root /home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted
