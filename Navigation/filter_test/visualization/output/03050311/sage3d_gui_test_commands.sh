#!/bin/bash
# SAGE-3D GUI test: one example scene per room count (1–17, 20).
# Run from: /home/user/jingwen/SpatialGym/Navigation/scene_test/sage3d_scene
#   ./run_test_sage3d.sh --scene_dir <SCENE_DIR>

SAGE3D_ROOT="/home/user/jingwen/Data/scene_assets/SAGE-3D"
cd /home/user/jingwen/SpatialGym/Navigation/scene_test/sage3d_scene 2>/dev/null || true

echo "SAGE-3D GUI test: one scene per room count."
echo "Run from: /home/user/jingwen/SpatialGym/Navigation/scene_test/sage3d_scene"
echo ""
printf "%-4s %s\n" "Room" "Command"
echo "--------------------------------------------------------------------------------"

printf "%-4s %s\n" "1" "./run_test_sage3d.sh --scene_dir $SAGE3D_ROOT/0002_839955"
printf "%-4s %s\n" "2" "./run_test_sage3d.sh --scene_dir $SAGE3D_ROOT/0001_839920"
printf "%-4s %s\n" "3" "./run_test_sage3d.sh --scene_dir $SAGE3D_ROOT/0008_840170"
printf "%-4s %s\n" "4" "./run_test_sage3d.sh --scene_dir $SAGE3D_ROOT/0022_840117"
printf "%-4s %s\n" "5" "./run_test_sage3d.sh --scene_dir $SAGE3D_ROOT/0040_839882"
printf "%-4s %s\n" "6" "./run_test_sage3d.sh --scene_dir $SAGE3D_ROOT/0012_840878"
printf "%-4s %s\n" "7" "./run_test_sage3d.sh --scene_dir $SAGE3D_ROOT/0010_840154"
printf "%-4s %s\n" "8" "./run_test_sage3d.sh --scene_dir $SAGE3D_ROOT/0017_840813"
printf "%-4s %s\n" "9" "./run_test_sage3d.sh --scene_dir $SAGE3D_ROOT/0011_840866"
printf "%-4s %s\n" "10" "./run_test_sage3d.sh --scene_dir $SAGE3D_ROOT/0225_840281"
printf "%-4s %s\n" "11" "./run_test_sage3d.sh --scene_dir $SAGE3D_ROOT/0227_840294"
printf "%-4s %s\n" "12" "./run_test_sage3d.sh --scene_dir $SAGE3D_ROOT/0013_840910"
printf "%-4s %s\n" "13" "./run_test_sage3d.sh --scene_dir $SAGE3D_ROOT/0287_840756"
printf "%-4s %s\n" "14" "./run_test_sage3d.sh --scene_dir $SAGE3D_ROOT/0305_840555"
printf "%-4s %s\n" "15" "./run_test_sage3d.sh --scene_dir $SAGE3D_ROOT/0366_840285"
printf "%-4s %s\n" "16" "./run_test_sage3d.sh --scene_dir $SAGE3D_ROOT/0354_840359"
printf "%-4s %s\n" "17" "./run_test_sage3d.sh --scene_dir $SAGE3D_ROOT/0358_840577"
printf "%-4s %s\n" "20" "./run_test_sage3d.sh --scene_dir $SAGE3D_ROOT/0732_841582"

echo ""
echo "Note: No scenes with 18 or 19 rooms in SAGE-3D."
