#!/bin/bash
# Terminal 1: 只加 bedroom 100 个
# Usage: conda activate internscenes && bash run_add_bedroom_100.sh

set -e
cd /home/user/jingwen/SpatialGym/Navigation/filter_test

python internscenes/batch_render_internscenes_gen.py \
  --add-scenes-per-type 100 \
  --room-types bedroom \
  --layout-info-root /home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Layout_info \
  --asset-library-root /home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Asset_Library \
  --converted-root /home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted

echo "[done] bedroom +100"
