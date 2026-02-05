"""
Step 3 RPY test: orientation change actions (rotation).

Usage (from Navigation root):
    cd /home/user/jingwen/SpatialGym/Navigation
    /home/user/isaacsim/python.sh camera_test/tests/test_step3_rpy.py

This will:
- Test orientation changes (TURN_YAW, TURN_PITCH, TURN_ROLL)
- Output: camera_test/output/actions/rpy/step3_*.png
"""

import sys
from camera_test.scripts.camera_controller import CameraPose
from camera_test.scripts.hssd_camera_move_demo import test_rpy_actions


def main() -> None:
    """Run RPY orientation change tests."""
    initial_pose = CameraPose(x=5.0, y=5.0, z=1.6, yaw=-135.0, pitch=0.0, roll=0.0)

    print("=" * 80)
    print("TEST: Orientation Changes (RPY)")
    print("=" * 80)
    rpy_paths = test_rpy_actions(
        scene_id="102343992",
        initial_pose=initial_pose,
        headless=False,
    )

    if not rpy_paths:
        print("✗ RPY test failed (no images saved).")
        sys.exit(1)
    else:
        print(f"✓ RPY test succeeded. Saved {len(rpy_paths)} frames.")
        print("  Output directory: camera_test/output/actions/rpy/")
        print("\nReview the output images to verify each rotation works as expected.")


if __name__ == "__main__":
    main()

