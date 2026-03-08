#!/bin/bash
# [TEMP] InternScenes-Gen: livingroom + diningroom, 100 scenes each.
# Step 1: Generate scene list (living 100 + dining 100)
# Step 2: Batch convert to USD (ceiling + ceiling lights excluded)
# Step 3: (optional) Test one scene in Isaac Sim
# Step 4: Batch render (Isaac Sim headless)
# Run from filter_test or from temp; scripts are invoked from filter_test.

set -e
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FILTER_TEST_DIR="$(cd "$THIS_DIR/.." && pwd)"
cd "$FILTER_TEST_DIR"

LAYOUT_ROOT="${LAYOUT_ROOT:-/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Layout_info}"
ASSET_ROOT="${ASSET_ROOT:-/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Asset_Library}"
CONVERTED_ROOT="${CONVERTED_ROOT:-/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted}"
GLB2USD="${GLB2USD:-/home/user/jingwen/SpatialGym/Navigation/data_converter/scene_format_convert/glb2usd.py}"
SCENE_LIST="$FILTER_TEST_DIR/scene_lists/internscenes/internscenes_gen_scenes_living_dining.json"

echo "========== Step 1: Scene list (livingroom 100 + diningroom 100) =========="
python3 internscenes/scene_list_internscenes_gen.py \
  --layout-info-root "$LAYOUT_ROOT" \
  --room-types livingroom diningroom \
  --max-scenes-per-type 100 \
  --output "$SCENE_LIST"
echo ""

echo "========== Step 2: Batch convert (run manually with conda internscenes) =========="
echo "  conda activate internscenes"
echo "  cd $FILTER_TEST_DIR"
echo "  python internscenes/convert_internscenes_gen_batch.py --scene-list $SCENE_LIST \\"
echo "    --layout-info-root $LAYOUT_ROOT \\"
echo "    --asset-library-root $ASSET_ROOT \\"
echo "    --glb2usd-script $GLB2USD"
echo ""

echo "========== Step 3 (optional): Test one USD =========="
echo "  /home/user/isaacsim/python.sh $FILTER_TEST_DIR/../scene_test/internscene_scene/scripts/01_test_internscene_scene.py --scene_path $CONVERTED_ROOT/livingroom/5028/composed_scene.usd"
echo ""

echo "========== Step 4: Batch render (run after convert) =========="
echo "  cd $FILTER_TEST_DIR"
echo "  python internscenes/batch_render_internscenes_gen.py \\"
echo "    --layout-info-root $LAYOUT_ROOT \\"
echo "    --asset-library-root $ASSET_ROOT \\"
echo "    --converted-root $CONVERTED_ROOT \\"
echo "    --glb2usd-script $GLB2USD \\"
echo "    --room-types livingroom diningroom \\"
echo "    --scenes-per-type 100 \\"
echo "    --skip-existing-usd --skip-existing-renders"
echo ""
echo "Done. Run Step 2 (convert) then Step 4 (render) as needed."
