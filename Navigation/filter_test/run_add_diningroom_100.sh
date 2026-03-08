#!/bin/bash
# Terminal 2: 只加 diningroom 100 个
# Usage: conda activate internscenes && bash run_add_diningroom_100.sh

set -e
cd /home/user/jingwen/SpatialGym/Navigation/filter_test

python internscenes/batch_render_internscenes_gen.py \
  --add-scenes-per-type 100 \
  --room-types diningroom \
  --layout-info-root /home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Layout_info \
  --asset-library-root /home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Asset_Library \
  --converted-root /home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted

echo "[done] diningroom +100"
