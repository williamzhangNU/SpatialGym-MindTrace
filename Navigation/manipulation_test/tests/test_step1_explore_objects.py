"""
Step 1: Explore scene objects.

Usage (from Navigation root):
    cd /home/user/jingwen/SpatialGym/Navigation
    /home/user/isaacsim/python.sh manipulation_test/tests/test_step1_explore_objects.py

This will:
- Explore all prims in the scene
- Identify object types and hierarchy
- Find potentially manipulatable objects (doors, chairs, etc.)
- Check for physics-enabled objects
"""

import sys
from manipulation_test.scripts.explore_scene_objects import explore_scene_objects


def main() -> None:
    """Run scene object exploration."""
    print("=" * 80)
    print("TEST: Scene Object Exploration")
    print("=" * 80)
    print()
    
    prims = explore_scene_objects(
        scene_id="102343992",
        headless=False,
        max_depth=5,
    )
    
    if not prims:
        print("✗ Exploration failed (no prims found).")
        sys.exit(1)
    else:
        print(f"✓ Exploration succeeded. Found {len(prims)} prims.")
        print("\nReview the output above to understand the scene structure.")


if __name__ == "__main__":
    main()
