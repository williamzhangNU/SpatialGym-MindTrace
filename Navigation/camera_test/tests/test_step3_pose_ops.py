"""
Step 3 test: verify CameraPose and CameraController relative motions.

This test does NOT touch Isaac Sim. It only prints poses so you can check
the math is consistent with your intuition from the docs in Tutorials/.

Usage:
    cd /home/user/jingwen/SpatialGym/Navigation
    /home/user/isaacsim/python.sh camera_test/tests/test_step3_pose_ops.py
"""

from camera_test.scripts.camera_controller import CameraController, CameraPose


def print_pose(step: str, pose: CameraPose) -> None:
    x, y, z, yaw, pitch, roll = pose.as_tuple()
    print(
        f"{step}: "
        f"pos=({x:.3f}, {y:.3f}, {z:.3f}), "
        f"yaw={yaw:.1f}, pitch={pitch:.1f}, roll={roll:.1f}"
    )


def main() -> None:
    # Start from a simple initial pose (roughly "standing at origin, facing +X")
    pose = CameraPose(x=0.0, y=0.0, z=1.6, yaw=0.0, pitch=0.0, roll=0.0)
    controller = CameraController(pose)

    print("=== Step 3: Camera pose + relative motion primitives ===")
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


if __name__ == "__main__":
    main()


