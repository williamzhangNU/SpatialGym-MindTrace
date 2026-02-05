"""
Step 3 Schema test: position change actions (translation).

Usage (from Navigation root):
    cd /home/user/jingwen/SpatialGym/Navigation
    /home/user/isaacsim/python.sh camera_test/tests/test_step3_schema.py

This will:
- Test position changes (MOVE, MOVE_UP, MOVE_DOWN)
- Test orientation changes (TURN_LEFT, TURN_RIGHT, TURN_AROUND, LOOK_UP, LOOK_DOWN)
- Output: camera_test/output/actions/schema/step3_*.png
"""

import sys
from camera_test.scripts.camera_controller import CameraPose
from camera_test.scripts.hssd_camera_move_demo import test_schema_actions


def main() -> None:
    """Run schema action tests."""
    initial_pose = CameraPose(x=5.0, y=5.0, z=1.6, yaw=-135.0, pitch=0.0, roll=0.0)

    print("=" * 80)
    print("TEST: Position Changes (Schema)")
    print("=" * 80)
    schema_paths = test_schema_actions(
        scene_id="102343992",
        initial_pose=initial_pose,
        headless=False,
    )

    if not schema_paths:
        print("✗ Schema test failed (no images saved).")
        sys.exit(1)
    else:
        print(f"✓ Schema test succeeded. Saved {len(schema_paths)} frames.")
        print("  Output directory: camera_test/output/actions/schema/")
        print("\nReview the output images to verify each action works as expected.")


if __name__ == "__main__":
    main()

