
# run:
# /home/user/isaacsim/python.sh manipulation_test/tests/test_step1_explore_objects.py \
#   --usd-path /home/user/jingwen/Data/scene_assets/interioragent-scenes/kujiale_0021/kujiale_0021.usda

## output:
# ✓ Metadata saved to: /home/user/jingwen/SpatialGym/Navigation/manipulation_test/output/scene_metadata_kujiale_0021.json
#   Total prims: 3086
#   Manipulatable objects: 1805

"""
Step 1: Explore scene objects.

Usage (from Navigation root):
    cd /home/user/jingwen/SpatialGym/Navigation

    # Default: HSSD scene
    /home/user/isaacsim/python.sh manipulation_test/tests/test_step1_explore_objects.py

    # Custom USD scene (e.g., InteriorAgent kujiale_0021)
    /home/user/isaacsim/python.sh manipulation_test/tests/test_step1_explore_objects.py \
        --usd-path /home/user/jingwen/Data/scene_assets/interioragent-scenes/kujiale_0021/kujiale_0021.usda

    # Isaac Sim built-in environment
    /home/user/isaacsim/python.sh manipulation_test/tests/test_step1_explore_objects.py \
        --usd-path /Isaac/Environments/Simple_Room/simple_room.usd

This will:
- Explore all prims in the scene
- Identify object types and hierarchy
- Find potentially manipulatable objects (doors, chairs, etc.)
- Check for physics-enabled objects
- Detect articulations/joints (for doors, drawers, etc.)
- Save metadata to JSON file for analysis
"""

import argparse
import sys
from manipulation_test.scripts.explore_scene_objects import explore_scene_objects


def main() -> None:
    """Run scene object exploration."""
    parser = argparse.ArgumentParser(description="Step 1: Explore scene objects (dataset-agnostic).")
    parser.add_argument(
        "--usd-path",
        type=str,
        default=None,
        help="Path to USD/USDA scene file. If None, uses default HSSD scene.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run in headless mode (no GUI).",
    )
    args = parser.parse_args()

    print("=" * 80)
    print("TEST: Scene Object Exploration")
    print("=" * 80)
    print(f"USD path: {args.usd_path or '[default HSSD scene]'}")
    print(f"Headless: {args.headless}")
    print()
    
    prims = explore_scene_objects(
        usd_path=args.usd_path,
        headless=args.headless,
        max_depth=5,
    )
    
    if not prims:
        print("✗ Exploration failed (no prims found).")
        sys.exit(1)
    else:
        print(f"✓ Exploration succeeded. Found {len(prims)} prims.")
        print("\nReview the output above to understand the scene structure.")
        print("Metadata JSON file saved in: manipulation_test/output/")


if __name__ == "__main__":
    main()

"""
Output:
  Frame 0/60
  Frame 20/60
  Frame 40/60
✓ Scene loaded successfully

Exploring scene structure...

Starting prim exploration...
  Root prim: /
  Explored 100 prims...
  Explored 200 prims...
  Explored 300 prims...
  Explored 400 prims...
  Explored 500 prims...
  Explored 600 prims...
  Explored 700 prims...
  Explored 800 prims...
  Explored 900 prims...
  Explored 1000 prims...
  Explored 1100 prims...
  Explored 1200 prims...
  Explored 1300 prims...
  Explored 1400 prims...
  Explored 1500 prims...
  Explored 1600 prims...
  Explored 1700 prims...
  Explored 1800 prims...
  Explored 1900 prims...
  Explored 2000 prims...
  Explored 2100 prims...
  Explored 2200 prims...
  Explored 2300 prims...
  Explored 2400 prims...
  Explored 2500 prims...
  Explored 2600 prims...
  Explored 2700 prims...
  Explored 2800 prims...
  Explored 2900 prims...
  Explored 3000 prims...
✓ Collected 3086 prims
================================================================================
SCENE SUMMARY
================================================================================
Total prims found: 3086

Prim types:
  Xform: 1728
  Mesh: 1354
  Camera: 4

Potentially manipulatable objects: 1805

Top manipulatable candidates:
  - /Root/Meshes/kitchen_753/other_cooker_0000/Meshes/other_cooker_0000 (Xform)
    Position: (0, 0, -0.07111762464046478)
  - /Root/Meshes/kitchen_753/other_cooker_0001/Meshes/other_cooker_0001 (Xform)
    Position: (0, 0, -0.004325623624026775)
  - /Root/Meshes/kitchen_753/other_cooker_0002/Meshes/other_cooker_0002 (Xform)
    Position: (0, 0, -0.0037780380807816982)
  - /Root/Meshes/kitchen_753/basin_0000/Meshes/basin_0000 (Xform)
    Position: (0, 0, -0.1441975235939026)
  - /Root/Meshes/kitchen_753/bathroom_product_0000/Meshes/bathroom_product_0000 (Xform)
    Position: (0, 0, -0.23332130908966064)
  - /Root/Meshes/kitchen_753/bowl_0000/Meshes/bowl_0000 (Xform)
    Position: (0, 0, -0.03953710198402405)
  - /Root/Meshes/kitchen_753/bowl_0001/Meshes/bowl_0001 (Xform)
    Position: (0, 0, -0.02942652255296707)
  - /Root/Meshes/kitchen_753/cup_0000/Meshes/cup_0000 (Xform)
    Position: (0, 0, -0.028266802430152893)
  - /Root/Meshes/kitchen_753/cup_0005/Meshes/cup_0005 (Xform)
    Position: (0, 0, -0.03562932461500168)
  - /Root/Meshes/kitchen_753/plate_0000/Meshes/plate_0000 (Xform)
    Position: (0, 0, -0.008912479504942894)
  - /Root/Meshes/kitchen_753/plate_0001/Meshes/plate_0001 (Xform)
    Position: (0, 0, -0.010004454292356968)
  - /Root/Meshes/kitchen_753/plate_0002/Meshes/plate_0002 (Xform)
    Position: (0, 0, -0.008237220346927643)
  - /Root/Meshes/kitchen_753/spoon_0000/Meshes/spoon_0000 (Xform)
    Position: (0, 0, -0.0050966436974704266)
  - /Root/Meshes/kitchen_753/spoon_0001/Meshes/spoon_0001 (Xform)
    Position: (0, 0, -0.007546096574515104)
  - /Root/Meshes/kitchen_753/spoon_0002/Meshes/spoon_0002 (Xform)
    Position: (0, 0, -0.005607387982308865)
  - /Root/Meshes/kitchen_753/ceiling_light_0000/Meshes/ceiling_light_0000 (Xform)
    Position: (0, 0, -0.0221016313880682)
  - /Root/Meshes/kitchen_753/tooling_0000/Meshes/tooling_0000 (Xform)
    Position: (0, 0, -0.002386686624959111)
  - /Root/Meshes/kitchen_753/tablecloth_0000 (Xform)
    Position: (13.892481048700542, -0.7115784262161354, 0.8558453791009805)
  - /Root/Meshes/kitchen_753/tablecloth_0000/Meshes/tablecloth_0000 (Xform)
    Position: (0, 0, -0.010848571546375751)
  - /Root/Meshes/kitchen_753/tablecloth_0000/Meshes/tablecloth_0000/mesh_0000 (Xform)
    Position: (-0.4059410095213707, -0.566986083984375, 9.29555988311779)

Prims with physics: 207

Top physics-enabled prims:
  - /Root/Meshes/kitchen_753/other_cooker_0000/Meshes/other_cooker_0000 (Xform)
  - /Root/Meshes/kitchen_753/other_cooker_0001/Meshes/other_cooker_0001 (Xform)
  - /Root/Meshes/kitchen_753/other_cooker_0002/Meshes/other_cooker_0002 (Xform)
  - /Root/Meshes/kitchen_753/basin_0000/Meshes/basin_0000 (Xform)
  - /Root/Meshes/kitchen_753/bathroom_product_0000/Meshes/bathroom_product_0000 (Xform)
  - /Root/Meshes/kitchen_753/bowl_0000/Meshes/bowl_0000 (Xform)
  - /Root/Meshes/kitchen_753/bowl_0001/Meshes/bowl_0001 (Xform)
  - /Root/Meshes/kitchen_753/cup_0000/Meshes/cup_0000 (Xform)
  - /Root/Meshes/kitchen_753/cup_0005/Meshes/cup_0005 (Xform)
  - /Root/Meshes/kitchen_753/plate_0000/Meshes/plate_0000 (Xform)

================================================================================
DETAILED PRIM INFORMATION (Sample)
================================================================================

Path: /Root
  Type: Xform
  Depth: 0
  Children: 2
  Manipulatable: False
  Has Physics: False

Path: /Root/Meshes/kitchen_753/other_cooker_0000
  Type: Xform
  Depth: 3
  Children: 2
  Manipulatable: False
  Has Physics: False
  Position: (12.667709197997963, 0.6672520294185518, 0.8512233161968403)
  Rotation: (1, -0, 0, -0)

Path: /Root/Meshes/kitchen_753/other_cooker_0000/Meshes/other_cooker_0000
  Type: Xform
  Depth: 5
  Children: 25
  Manipulatable: True
  Has Physics: True
  Position: (0, 0, -0.07111762464046478)
  Rotation: (1, -0, 0, -0)

Path: /Root/Meshes/kitchen_753/other_cooker_0000/Meshes/other_cooker_0000/mesh_0000
  Type: Xform
  Depth: 6
  Children: 2
  Manipulatable: False
  Has Physics: False
  Position: (0.005645751951306011, 0.026412963867073813, 70.83486175537087)
  Rotation: (1, -0, 0, -0)

Path: /Root/Meshes/kitchen_753/other_cooker_0000/Meshes/other_cooker_0000/mesh_0000/SM_Clutter_0012_Part_0000
  Type: Mesh
  Depth: 7
  Children: 0
  Manipulatable: False
  Has Physics: False

Path: /Root/Meshes/kitchen_753/other_cooker_0000/Meshes/other_cooker_0000/mesh_0001
  Type: Xform
  Depth: 6
  Children: 2
  Manipulatable: False
  Has Physics: False
  Position: (0.005645751951306011, 0.026412963867073813, 70.83486175537087)
  Rotation: (1, -0, 0, -0)

Path: /Root/Meshes/kitchen_753/other_cooker_0000/Meshes/other_cooker_0000/mesh_0001/SM_Clutter_0013_Part_0000
  Type: Mesh
  Depth: 7
  Children: 0
  Manipulatable: False
  Has Physics: False

Path: /Root/Meshes/kitchen_753/other_cooker_0000/Meshes/other_cooker_0000/mesh_0002
  Type: Xform
  Depth: 6
  Children: 2
  Manipulatable: False
  Has Physics: False
  Position: (0.005645751951306011, 0.026412963867073813, 70.83486175537087)
  Rotation: (1, -0, 0, -0)

Path: /Root/Meshes/kitchen_753/other_cooker_0000/Meshes/other_cooker_0000/mesh_0002/SM_Clutter_0014_Part_0000
  Type: Mesh
  Depth: 7
  Children: 0
  Manipulatable: False
  Has Physics: False

Path: /Root/Meshes/kitchen_753/other_cooker_0000/Meshes/other_cooker_0000/mesh_0003
  Type: Xform
  Depth: 6
  Children: 2
  Manipulatable: False
  Has Physics: False
  Position: (0.005645751951306011, 0.026412963867073813, 70.83486175537087)
  Rotation: (1, -0, 0, -0)

================================================================================
Exploration complete!
================================================================================

DEBUG: save_metadata = True, all_prims count = 3086
DEBUG: Entering save_metadata block
DEBUG: metadata_output_path is None, generating default path
DEBUG: Generated metadata_output_path = /home/user/jingwen/SpatialGym/Navigation/manipulation_test/output/metadata/scene_metadata_kujiale_0021.json

================================================================================
Saving metadata to JSON...
================================================================================
DEBUG: About to call save_metadata_to_json with 3086 prims
DEBUG: Attempting to save metadata to /home/user/jingwen/SpatialGym/Navigation/manipulation_test/output/metadata/scene_metadata_kujiale_0021.json
DEBUG: Opening file for writing...
DEBUG: Writing JSON data (this may take a moment for large files)...
DEBUG: Setting file permissions...
✓ Metadata saved to: /home/user/jingwen/SpatialGym/Navigation/manipulation_test/output/metadata/scene_metadata_kujiale_0021.json
  Total prims: 3086
  Manipulatable objects: 1805
  Prims with semantics: 0
DEBUG: save_metadata_to_json completed

GUI window is open. Close it when done exploring.
Press Ctrl+C to exit.

"""