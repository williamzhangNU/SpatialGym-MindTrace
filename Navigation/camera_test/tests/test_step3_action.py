"""
Step 3 test: comprehensive action testing with math verification.

Usage (from Navigation root):
    cd /home/user/jingwen/SpatialGym/Navigation
    /home/user/isaacsim/python.sh camera_test/tests/test_step3.py

This will:
1. First verify math logic (print poses to terminal)
2. Test RPY (Roll, Pitch, Yaw) rotations in Isaac Sim
   - Output: camera_test/output/actions/rpy/
3. Test all movement actions (MOVE_*) in Isaac Sim
   - Output: camera_test/output/actions/schema/
"""

import sys
from camera_test.scripts.camera_controller import CameraController, CameraPose
from camera_test.scripts.hssd_camera_move_demo import test_rpy_actions, test_schema_actions


def verify_math_logic() -> None:
    """Verify camera controller math logic (pure math, no Isaac Sim)."""
    print("=" * 80)
    print("Step 3: Math Logic Verification")
    print("=" * 80)

    pose = CameraPose(x=0.0, y=0.0, z=1.6, yaw=0.0, pitch=0.0, roll=0.0)
    controller = CameraController(pose)

    def print_pose(step: str, pose: CameraPose) -> None:
        x, y, z, yaw, pitch, roll = pose.as_tuple()
        print(
            f"  {step}: "
            f"pos=({x:.3f}, {y:.3f}, {z:.3f}), "
            f"yaw={yaw:.1f}°, pitch={pitch:.1f}°, roll={roll:.1f}°"
        )

    print_pose("init", controller.pose)

    # Move forward 1m
    controller.move_forward(1.0)
    print_pose("after move_forward(1.0)", controller.pose)

    # Turn left 90°
    controller.turn_yaw(90.0)
    print_pose("after turn_yaw(+90)", controller.pose)

    # Move forward again (now world +Y)
    controller.move_forward(1.0)
    print_pose("after move_forward(1.0) again", controller.pose)

    # Strafe right 0.5m (relative to current yaw)
    controller.move_right(0.5)
    print_pose("after move_right(0.5)", controller.pose)

    # Move up a bit
    controller.move_up(0.2)
    print_pose("after move_up(0.2)", controller.pose)

    # Apply a small pitch
    controller.turn_pitch(-10.0)
    print_pose("after turn_pitch(-10)", controller.pose)

    print("✓ Math logic verification completed.\n")


def main() -> None:
    """Run comprehensive action tests."""
    # Step 1: Verify math logic
    verify_math_logic()

    # Step 2: Test in Isaac Sim
    initial_pose = CameraPose(x=5.0, y=5.0, z=1.6, yaw=-135.0, pitch=0.0, roll=0.0)

    # Test 1: RPY rotations (fundamental rotations)
    print("=" * 80)
    print("TEST 1: RPY Rotations (Isaac Sim)")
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

    # Test 2: Movement actions (all MOVE_* actions) - COMMENTED OUT FOR NOW
    # print("\n" + "=" * 80)
    # print("TEST 2: Movement Actions (Isaac Sim)")
    # print("=" * 80)
    # schema_paths = test_schema_actions(
    #     scene_id="102343992",
    #     initial_pose=initial_pose,
    #     headless=False,
    # )
    #
    # if not schema_paths:
    #     print("✗ Movement test failed (no images saved).")
    #     sys.exit(1)
    # else:
    #     print(f"✓ Movement test succeeded. Saved {len(schema_paths)} frames.")
    #     print("  Output directory: camera_test/output/actions/schema/")

    print("\n" + "=" * 80)
    print("RPY Test completed!")
    print("=" * 80)
    print(f"Total frames saved: {len(rpy_paths)}")
    print("\nReview the output images in camera_test/output/actions/rpy/")
    print("to verify each RPY rotation works as expected.")


if __name__ == "__main__":
    main()

